"""
MMAudio inference optimized for Google Colab free GPU (T4, 15GB VRAM).

Optimizations over demo.py:
  - float16 precision (T4 has native float16 Tensor Cores, not bfloat16)
  - torch.compile on hot-path functions for CUDA graph acceleration
  - Flash / memory-efficient SDPA attention backends enabled
  - TF32 matmul and cuDNN benchmark mode
  - Reduced default inference steps (15 vs 25)
  - Aggressive GPU memory cleanup between pipeline stages
  - Optional --fast mode (10 steps, small_16k model)

Usage:
  python colab_demo.py --video input.mp4 --prompt "ocean waves"
  python colab_demo.py --fast --video input.mp4 --prompt "ocean waves"
  python colab_demo.py --variant large_44k_v2 --video input.mp4 --prompt "ocean waves"
"""

import gc
import logging
import time
from argparse import ArgumentParser
from pathlib import Path

import torch
import torchaudio

from mmaudio.eval_utils import (ModelConfig, all_model_cfg, generate, load_video, make_video,
                                setup_eval_logging)
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

# ──────────────────────────────────────────────────────────────────────────────
# GPU acceleration flags (set before any CUDA operations)
# ──────────────────────────────────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

log = logging.getLogger()


def print_vram(label: str) -> None:
    """Print current and peak GPU VRAM usage."""
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / (2**30)
        peak = torch.cuda.max_memory_allocated() / (2**30)
        log.info(f'[VRAM] {label}: {used:.2f} GB used, {peak:.2f} GB peak')


def clear_gpu_memory() -> None:
    """Free unreferenced GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_optimization_summary(device: str, dtype: torch.dtype, variant: str, num_steps: int,
                               compiled: bool) -> None:
    """Print a summary of all active optimizations."""
    lines = [
        '',
        '=' * 60,
        '  MMAudio — Colab-Optimized Inference',
        '=' * 60,
        f'  Device:       {device}',
        f'  Dtype:        {dtype}',
        f'  Model:        {variant}',
        f'  Steps:        {num_steps}',
        f'  Compiled:     {compiled}',
        f'  TF32:         {torch.backends.cuda.matmul.allow_tf32}',
        f'  cuDNN bench:  {torch.backends.cudnn.benchmark}',
    ]
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (2**30)
        cap = torch.cuda.get_device_capability(0)
        lines.insert(3, f'  GPU:          {gpu_name} ({gpu_mem:.1f} GB, sm_{cap[0]}{cap[1]})')
    lines.append('=' * 60)
    lines.append('')
    print('\n'.join(lines))


@torch.inference_mode()
def main():
    setup_eval_logging()

    parser = ArgumentParser(description='MMAudio inference optimized for Google Colab free GPU')
    parser.add_argument('--variant',
                        type=str,
                        default='small_16k',
                        help='small_16k (default, fast), small_44k, medium_44k, '
                        'large_44k, large_44k_v2 (best quality)')
    parser.add_argument('--video', type=Path, help='Path to the video file')
    parser.add_argument('--prompt', type=str, help='Input prompt', default='')
    parser.add_argument('--negative_prompt', type=str, help='Negative prompt', default='')
    parser.add_argument('--duration', type=float, default=8.0)
    parser.add_argument('--cfg_strength', type=float, default=4.5)
    parser.add_argument('--num_steps', type=int, default=None,
                        help='Euler sampling steps (default: 15, original: 25)')

    parser.add_argument('--mask_away_clip', action='store_true')

    parser.add_argument('--output', type=Path, help='Output directory', default='./output')
    parser.add_argument('--seed', type=int, help='Random seed', default=42)
    parser.add_argument('--skip_video_composite', action='store_true')

    # Colab-specific flags
    parser.add_argument('--fast', action='store_true',
                        help='Ultra-fast mode: 10 steps with small_16k model')
    parser.add_argument('--no_compile', action='store_true',
                        help='Disable torch.compile (use if compilation fails)')
    parser.add_argument('--full_precision', action='store_true',
                        help='Use float32 instead of float16 (slower, more VRAM)')

    args = parser.parse_args()

    # Resolve default steps
    if args.num_steps is None:
        args.num_steps = 10 if args.fast else 15

    # --fast overrides
    if args.fast:
        args.variant = 'small_16k'
        log.info('Fast mode: small_16k model, %d steps', args.num_steps)

    if args.variant not in all_model_cfg:
        raise ValueError(f'Unknown model variant: {args.variant}')
    model: ModelConfig = all_model_cfg[args.variant]
    model.download_if_needed()
    seq_cfg = model.seq_cfg

    if args.video:
        video_path: Path = Path(args.video).expanduser()
    else:
        video_path = None
    prompt: str = args.prompt
    negative_prompt: str = args.negative_prompt
    output_dir: str = args.output.expanduser()
    seed: int = args.seed
    num_steps: int = args.num_steps
    duration: float = args.duration
    cfg_strength: float = args.cfg_strength
    skip_video_composite: bool = args.skip_video_composite
    mask_away_clip: bool = args.mask_away_clip

    # Device and dtype
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        log.warning('CUDA/MPS are not available, running on CPU')

    if args.full_precision:
        dtype = torch.float32
    else:
        dtype = torch.float16

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    net: MMAudio = get_my_mmaudio(model.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(model.model_path, map_location=device, weights_only=True))
    log.info(f'Loaded weights from {model.model_path}')
    print_vram('After model load')

    # torch.compile hot-path functions
    compiled = False
    if not args.no_compile and device == 'cuda':
        try:
            net.preprocess_conditions = torch.compile(net.preprocess_conditions,
                                                      mode='reduce-overhead')
            net.predict_flow = torch.compile(net.predict_flow, mode='reduce-overhead')
            compiled = True
            log.info('torch.compile applied to preprocess_conditions and predict_flow')
        except Exception as e:
            log.warning(f'torch.compile failed, using eager mode: {e}')

    # Misc setup
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

    feature_utils = FeaturesUtils(tod_vae_ckpt=model.vae_path,
                                  synchformer_ckpt=model.synchformer_ckpt,
                                  enable_conditions=True,
                                  mode=model.mode,
                                  bigvgan_vocoder_ckpt=model.bigvgan_16k_path,
                                  need_vae_encoder=False)
    feature_utils = feature_utils.to(device, dtype).eval()
    print_vram('After feature_utils load')

    print_optimization_summary(device, dtype, args.variant, num_steps, compiled)

    # Load video
    if video_path is not None:
        log.info(f'Using video {video_path}')
        video_info = load_video(video_path, duration)
        clip_frames = video_info.clip_frames
        sync_frames = video_info.sync_frames
        duration = video_info.duration_sec
        if mask_away_clip:
            clip_frames = None
        else:
            clip_frames = clip_frames.unsqueeze(0)
        sync_frames = sync_frames.unsqueeze(0)
    else:
        log.info('No video provided -- text-to-audio mode')
        clip_frames = sync_frames = None

    clear_gpu_memory()

    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    log.info(f'Prompt: {prompt}')
    log.info(f'Negative prompt: {negative_prompt}')

    # Generate
    t_start = time.perf_counter()
    audios = generate(clip_frames,
                      sync_frames, [prompt],
                      negative_text=[negative_prompt],
                      feature_utils=feature_utils,
                      net=net,
                      fm=fm,
                      rng=rng,
                      cfg_strength=cfg_strength)
    if device == 'cuda':
        torch.cuda.synchronize()
    t_gen = time.perf_counter() - t_start
    log.info(f'Generation took {t_gen:.2f}s')
    print_vram('After generation')

    audio = audios.float().cpu()[0]
    clear_gpu_memory()

    # Save
    if video_path is not None:
        save_path = output_dir / f'{video_path.stem}.flac'
    else:
        safe_filename = prompt.replace(' ', '_').replace('/', '_').replace('.', '')
        save_path = output_dir / f'{safe_filename}.flac'
    torchaudio.save(save_path, audio, seq_cfg.sampling_rate)
    log.info(f'Audio saved to {save_path}')

    if video_path is not None and not skip_video_composite:
        video_save_path = output_dir / f'{video_path.stem}.mp4'
        make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)
        log.info(f'Video saved to {output_dir / video_save_path}')

    print_vram('Final')
    if torch.cuda.is_available():
        log.info('Peak memory usage: %.2f GB', torch.cuda.max_memory_allocated() / (2**30))


if __name__ == '__main__':
    main()
