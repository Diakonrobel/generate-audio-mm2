import gc
import logging
import math
from argparse import ArgumentParser
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from torchvision.transforms import v2

from mmaudio.eval_utils import (ModelConfig, VideoInfo, all_model_cfg, generate, load_image,
                                load_video, make_video, setup_eval_logging)
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.sequence_config import SequenceConfig
from mmaudio.model.utils.features_utils import FeaturesUtils

# ──────────────────────────────────────────────────────────────────────────────
# GPU ACCELERATION SETTINGS
# ──────────────────────────────────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

log = logging.getLogger()

# ──────────────────────────────────────────────────────────────────────────────
# DEVICE SETUP
# ──────────────────────────────────────────────────────────────────────────────
device = 'cpu'
dtype = torch.bfloat16

if torch.cuda.is_available():
    device = 'cuda'
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
    log.info(f'Using GPU: {gpu_name} with {gpu_mem:.1f} GB VRAM')
    print(f'🚀 Using GPU: {gpu_name} with {gpu_mem:.1f} GB VRAM')

    if torch.cuda.get_device_capability(0)[0] < 8:
        dtype = torch.float16
        print(f'⚠️ GPU compute capability < 8.0, using float16 instead of bfloat16')
elif torch.backends.mps.is_available():
    device = 'mps'
    print('🍎 Using Apple MPS')
else:
    log.warning('CUDA/MPS are not available, running on CPU')
    print('⚠️ Running on CPU — inference will be very slow!')

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
MAX_CHUNK_DURATION = 8.0
MAX_TOTAL_DURATION = 300.0

AUDIO_SCENE_LABELS = [
    # Nature & Weather
    "ocean waves crashing on a beach",
    "rain falling on the ground",
    "thunderstorm with lightning",
    "strong wind blowing through trees",
    "waterfall flowing",
    "river stream flowing over rocks",
    "snowstorm blizzard wind",
    # Animals
    "dog barking",
    "cat meowing",
    "birds chirping and singing in trees",
    "horse galloping on dirt",
    "rooster crowing on a farm",
    "insects buzzing",
    "wolf howling",
    "frogs croaking near a pond",
    "cows mooing on a farm",
    "sheep bleating",
    "elephant trumpeting",
    "lion roaring",
    # Human Activities
    "people talking and having a conversation",
    "crowd cheering at a sports stadium",
    "audience clapping and applause",
    "baby crying",
    "person laughing",
    "footsteps walking on pavement",
    "person running on ground",
    "person singing",
    "children playing and shouting outdoors",
    "person breathing heavily",
    # Music
    "piano music playing",
    "acoustic guitar strumming",
    "drums and percussion beating",
    "orchestra performing classical music",
    "electronic dance music",
    "violin playing",
    "trumpet playing",
    "rock band performing on stage",
    # Urban & Transportation
    "cars driving on a highway",
    "city traffic with car horns honking",
    "train moving on railroad tracks",
    "airplane flying overhead",
    "helicopter flying in the sky",
    "motorcycle engine revving",
    "bus driving on a city street",
    "bicycle riding on a path",
    "ambulance siren wailing",
    "police car siren",
    "fire truck siren",
    "boat engine on water",
    # Indoor & Domestic
    "typing on a computer keyboard",
    "door opening and closing",
    "cooking and sizzling food in a kitchen",
    "glass shattering and breaking",
    "clock ticking",
    "phone ringing",
    "vacuum cleaner running",
    "water running from a faucet",
    "boiling water in a kettle whistling",
    # Construction & Industrial
    "construction site hammering and drilling",
    "chainsaw cutting wood",
    "factory machinery operating",
    # Sports
    "basketball bouncing on a court",
    "tennis racket hitting a ball",
    "swimming and splashing in water",
    "skateboard rolling on concrete",
    # Nature Environments
    "forest with rustling leaves and wind",
    "campfire crackling and burning",
    "crickets chirping at night",
    # Water
    "underwater bubbles",
    "waves lapping gently on shore",
    "boat sailing through waves",
    # Action & Events
    "explosion blast",
    "gunfire and shooting",
    "fireworks display crackling and booming",
    "rocket launching with roar",
    # Miscellaneous
    "church bells ringing",
    "alarm clock buzzing",
    "metal clanging and banging",
    "coins dropping on a surface",
    "ice cracking",
    "busy restaurant ambiance with chatter",
    "quiet office with subtle hum",
    "thunder rumbling",
    "gentle breeze through grass",
    "steam hissing",
    "paper rustling",
    "crowd murmuring in a large hall",
]

model: ModelConfig = all_model_cfg['large_44k_v2']
model.download_if_needed()
output_dir = Path('./output/gradio')
output_dir.mkdir(exist_ok=True, parents=True)

setup_eval_logging()


# ──────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ──────────────────────────────────────────────────────────────────────────────
def get_model() -> tuple[MMAudio, FeaturesUtils, SequenceConfig]:
    seq_cfg = model.seq_cfg

    net: MMAudio = get_my_mmaudio(model.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(model.model_path, map_location=device, weights_only=True))
    log.info(f'Loaded weights from {model.model_path}')

    if device == 'cuda' and hasattr(torch, 'compile'):
        try:
            net = torch.compile(net, mode='reduce-overhead', fullgraph=False)
            print('⚡ Model compiled with torch.compile for faster inference')
        except Exception as e:
            log.warning(f'torch.compile failed, using eager mode: {e}')
            print(f'⚠️ torch.compile not available, using standard mode')

    feature_utils = FeaturesUtils(tod_vae_ckpt=model.vae_path,
                                  synchformer_ckpt=model.synchformer_ckpt,
                                  enable_conditions=True,
                                  mode=model.mode,
                                  bigvgan_vocoder_ckpt=model.bigvgan_16k_path,
                                  need_vae_encoder=False)
    feature_utils = feature_utils.to(device, dtype).eval()

    return net, feature_utils, seq_cfg


net, feature_utils, seq_cfg = get_model()

# ──────────────────────────────────────────────────────────────────────────────
# PRECOMPUTE CLIP TEXT FEATURES FOR AUTO-PROMPTING
# ──────────────────────────────────────────────────────────────────────────────
print('🔍 Precomputing CLIP label features for auto-prompting...')
with torch.inference_mode():
    _label_tokens = feature_utils.tokenizer(AUDIO_SCENE_LABELS).to(device)
    _label_text_raw = feature_utils.clip_model.encode_text(_label_tokens, normalize=False)
    _label_pooled = _label_text_raw[
        torch.arange(len(AUDIO_SCENE_LABELS), device=_label_text_raw.device),
        _label_tokens.argmax(dim=-1)
    ]
    if (hasattr(feature_utils.clip_model, 'text_projection')
            and feature_utils.clip_model.text_projection is not None):
        _label_pooled = _label_pooled @ feature_utils.clip_model.text_projection
    _cached_label_features = F.normalize(_label_pooled, dim=-1)
print(f'✅ Cached {len(AUDIO_SCENE_LABELS)} label embeddings for auto-prompting')


# ──────────────────────────────────────────────────────────────────────────────
# GPU MEMORY UTILITIES
# ──────────────────────────────────────────────────────────────────────────────
def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ──────────────────────────────────────────────────────────────────────────────
# AUTO-PROMPT HELPERS
# ──────────────────────────────────────────────────────────────────────────────
_clip_frame_transform = v2.Compose([
    v2.Resize((384, 384), interpolation=v2.InterpolationMode.BICUBIC),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


def _resolve_video_path(video_path) -> str:
    if not isinstance(video_path, (str, Path)):
        if hasattr(video_path, 'value'):
            return str(video_path.value)
        return str(video_path)
    return str(video_path)


def sample_video_frames(video_path, num_frames: int = 8,
                        max_duration: float = None) -> list[np.ndarray]:
    video_path = _resolve_video_path(video_path)
    frames = []
    try:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            if container.duration is not None:
                video_duration = float(container.duration) / 1_000_000
            elif stream.duration and stream.time_base:
                video_duration = float(stream.duration * stream.time_base)
            else:
                video_duration = 30.0

            if max_duration is not None:
                video_duration = min(video_duration, max_duration)

            if video_duration <= 0:
                return frames

            target_times = np.linspace(0, video_duration, num_frames, endpoint=False)
            next_idx = 0

            stream.thread_type = 'AUTO'
            for packet in container.demux(stream):
                for frame in packet.decode():
                    ft = frame.time
                    if ft is None:
                        continue
                    if next_idx < len(target_times) and ft >= target_times[next_idx]:
                        frames.append(frame.to_ndarray(format='rgb24'))
                        next_idx += 1
                    if next_idx >= len(target_times):
                        break
                if next_idx >= len(target_times):
                    break
    except Exception as e:
        log.warning(f'Failed to sample frames from video: {e}')

    return frames


@torch.inference_mode()
def auto_generate_prompt(video_path, duration: float, num_frames: int = 8,
                         top_k: int = 5) -> str:
    frames_np = sample_video_frames(video_path, num_frames=num_frames, max_duration=duration)
    if len(frames_np) == 0:
        return ""

    frame_tensors = torch.stack([
        torch.from_numpy(f).permute(2, 0, 1) for f in frames_np
    ])
    frame_tensors = _clip_frame_transform(frame_tensors)
    frame_tensors = feature_utils.clip_preprocess(frame_tensors)

    image_features = feature_utils.clip_model.encode_image(
        frame_tensors.to(device, dtype), normalize=True)

    similarities = image_features @ _cached_label_features.T
    avg_similarity = similarities.float().mean(dim=0)
    top_values, top_indices = avg_similarity.topk(min(top_k, len(AUDIO_SCENE_LABELS)))

    selected = [AUDIO_SCENE_LABELS[i] for i in top_indices.tolist()]
    return ", ".join(selected)


def crossfade_audio_chunks(chunks: list[torch.Tensor],
                           crossfade_samples: int) -> torch.Tensor:
    if len(chunks) == 0:
        return torch.zeros(1, 0)
    if len(chunks) == 1:
        return chunks[0]

    result = chunks[0]
    for i in range(1, len(chunks)):
        nxt = chunks[i]
        if (crossfade_samples > 0 and result.shape[-1] >= crossfade_samples
                and nxt.shape[-1] >= crossfade_samples):
            fade_out = torch.linspace(1.0, 0.0, crossfade_samples)
            fade_in = torch.linspace(0.0, 1.0, crossfade_samples)
            overlap = (result[..., -crossfade_samples:] * fade_out +
                       nxt[..., :crossfade_samples] * fade_in)
            result = torch.cat(
                [result[..., :-crossfade_samples], overlap, nxt[..., crossfade_samples:]], dim=-1)
        else:
            result = torch.cat([result, nxt], dim=-1)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# PROCESSING FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────
@torch.inference_mode()
def analyze_video_for_prompt(video: gr.Video, duration: float):
    if video is None:
        gr.Warning("Please upload a video first.")
        return ""
    prompt = auto_generate_prompt(video, min(duration, MAX_TOTAL_DURATION))
    if prompt:
        gr.Info(f"Auto-detected: {prompt}")
    else:
        gr.Warning("Could not detect scene content. Please enter a prompt manually.")
    return prompt


@torch.inference_mode()
def video_to_audio(video: gr.Video, prompt: str, negative_prompt: str, seed: int,
                   num_steps: int, cfg_strength: float, duration: float,
                   chunk_strategy: str, auto_describe: bool,
                   progress=gr.Progress(track_tqdm=True)):

    if video is None:
        gr.Warning("Please upload a video file.")
        return None, prompt

    duration = min(duration, MAX_TOTAL_DURATION)

    rng = torch.Generator(device=device)
    if seed >= 0:
        rng.manual_seed(seed)
    else:
        rng.seed()

    # Auto-generate prompt if needed
    if auto_describe and not prompt.strip():
        progress(0.02, desc="🔍 Analyzing video content...")
        prompt = auto_generate_prompt(video, duration)
        if prompt:
            gr.Info(f"Auto-generated prompt: {prompt}")

    if chunk_strategy == "Full Video (may OOM on long videos)" or duration <= MAX_CHUNK_DURATION:
        progress(0.1, desc="Loading video...")
        fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

        video_info = load_video(video, duration)
        clip_frames = video_info.clip_frames.unsqueeze(0)
        sync_frames = video_info.sync_frames.unsqueeze(0)
        duration = video_info.duration_sec

        seq_cfg.duration = duration
        net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

        progress(0.3, desc=f"Generating audio for {duration:.1f}s video...")
        audios = generate(clip_frames,
                          sync_frames, [prompt],
                          negative_text=[negative_prompt],
                          feature_utils=feature_utils,
                          net=net,
                          fm=fm,
                          rng=rng,
                          cfg_strength=cfg_strength)
        audio = audios.float().cpu()[0]

        progress(0.9, desc="Saving output...")
        current_time_string = datetime.now().strftime('%Y%m%d_%H%M%S')
        video_save_path = output_dir / f'{current_time_string}.mp4'
        make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)

    else:
        num_chunks = math.ceil(duration / MAX_CHUNK_DURATION)
        all_audio_chunks = []

        progress(0.05, desc=f"Processing {duration:.1f}s video in {num_chunks} chunks...")

        for i in range(num_chunks):
            chunk_start = i * MAX_CHUNK_DURATION
            chunk_dur = min(MAX_CHUNK_DURATION, duration - chunk_start)

            progress(i / num_chunks * 0.85 + 0.05,
                     desc=f"Processing chunk {i+1}/{num_chunks} ({chunk_dur:.1f}s)...")

            chunk_rng = torch.Generator(device=device)
            if seed >= 0:
                chunk_rng.manual_seed(seed + i)
            else:
                chunk_rng.seed()

            fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

            video_info = load_video(video, chunk_dur, load_all_frames=False,
                                    start_sec=chunk_start)

            if video_info.duration_sec <= 0 or video_info.clip_frames.shape[0] == 0:
                break

            clip_frames = video_info.clip_frames.unsqueeze(0)
            sync_frames = video_info.sync_frames.unsqueeze(0)
            actual_dur = video_info.duration_sec

            seq_cfg.duration = actual_dur
            net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len,
                                   seq_cfg.sync_seq_len)

            audios = generate(clip_frames,
                              sync_frames, [prompt],
                              negative_text=[negative_prompt],
                              feature_utils=feature_utils,
                              net=net,
                              fm=fm,
                              rng=chunk_rng,
                              cfg_strength=cfg_strength)
            chunk_audio = audios.float().cpu()[0]
            all_audio_chunks.append(chunk_audio)

            clear_gpu_memory()

        if not all_audio_chunks:
            gr.Warning("Could not generate audio for any video segment.")
            return None, prompt

        crossfade_samples = int(0.05 * seq_cfg.sampling_rate)
        audio = crossfade_audio_chunks(all_audio_chunks, crossfade_samples)

        target_samples = int(duration * seq_cfg.sampling_rate)
        if audio.shape[-1] > target_samples:
            audio = audio[..., :target_samples]

        progress(0.9, desc="Saving output...")

        video_info = load_video(video, duration)
        current_time_string = datetime.now().strftime('%Y%m%d_%H%M%S')
        video_save_path = output_dir / f'{current_time_string}.mp4'
        make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)

    clear_gpu_memory()
    progress(1.0, desc="Done!")
    return video_save_path, prompt


@torch.inference_mode()
def image_to_audio(image: gr.Image, prompt: str, negative_prompt: str, seed: int,
                   num_steps: int, cfg_strength: float, duration: float,
                   progress=gr.Progress(track_tqdm=True)):

    if image is None:
        gr.Warning("Please upload an image.")
        return None

    rng = torch.Generator(device=device)
    if seed >= 0:
        rng.manual_seed(seed)
    else:
        rng.seed()

    progress(0.1, desc="Loading image...")
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

    image_info = load_image(image)
    clip_frames = image_info.clip_frames.unsqueeze(0)
    sync_frames = image_info.sync_frames.unsqueeze(0)
    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    progress(0.3, desc="Generating audio...")
    audios = generate(clip_frames,
                      sync_frames, [prompt],
                      negative_text=[negative_prompt],
                      feature_utils=feature_utils,
                      net=net,
                      fm=fm,
                      rng=rng,
                      cfg_strength=cfg_strength,
                      image_input=True)
    audio = audios.float().cpu()[0]

    progress(0.9, desc="Saving output...")
    current_time_string = datetime.now().strftime('%Y%m%d_%H%M%S')
    video_save_path = output_dir / f'{current_time_string}.mp4'
    video_info = VideoInfo.from_image_info(image_info, duration, fps=Fraction(1))
    make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)

    clear_gpu_memory()
    progress(1.0, desc="Done!")
    return video_save_path


@torch.inference_mode()
def text_to_audio(prompt: str, negative_prompt: str, seed: int, num_steps: int,
                  cfg_strength: float, duration: float,
                  progress=gr.Progress(track_tqdm=True)):

    if not prompt.strip():
        gr.Warning("Please enter a text prompt.")
        return None

    rng = torch.Generator(device=device)
    if seed >= 0:
        rng.manual_seed(seed)
    else:
        rng.seed()

    progress(0.2, desc="Generating audio from text...")
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

    clip_frames = sync_frames = None
    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    audios = generate(clip_frames,
                      sync_frames, [prompt],
                      negative_text=[negative_prompt],
                      feature_utils=feature_utils,
                      net=net,
                      fm=fm,
                      rng=rng,
                      cfg_strength=cfg_strength)
    audio = audios.float().cpu()[0]

    progress(0.9, desc="Saving audio...")
    current_time_string = datetime.now().strftime('%Y%m%d_%H%M%S')
    audio_save_path = output_dir / f'{current_time_string}.flac'
    torchaudio.save(audio_save_path, audio, seq_cfg.sampling_rate)

    clear_gpu_memory()
    progress(1.0, desc="Done!")
    return audio_save_path


# ──────────────────────────────────────────────────────────────────────────────
# ENHANCED UI WITH GRADIO BLOCKS
# ──────────────────────────────────────────────────────────────────────────────

if torch.cuda.is_available():
    _gpu_name = torch.cuda.get_device_name(0)
    _gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
    gpu_info_text = f"🚀 **GPU:** {_gpu_name} ({_gpu_mem:.1f} GB VRAM) | **Dtype:** {dtype}"
else:
    gpu_info_text = "⚠️ Running on CPU — expect slow inference"

HEADER_MD = f"""
# 🎵 MMAudio — Multimodal Audio Synthesis

Generate high-quality audio from **video**, **images**, or **text prompts** using flow-matching neural networks.
Now with **AI-powered auto-prompting** — let CLIP analyze your video and suggest the best audio description!

<div style="display: flex; gap: 10px; margin: 10px 0;">
    <a href="https://hkchengrex.com/MMAudio/" target="_blank">
        <img src="https://img.shields.io/badge/🌐_Project_Page-blue?style=for-the-badge" alt="Project Page">
    </a>
    <a href="https://github.com/hkchengrex/MMAudio" target="_blank">
        <img src="https://img.shields.io/badge/💻_GitHub-black?style=for-the-badge" alt="GitHub">
    </a>
</div>

{gpu_info_text}
"""

TIPS_MD = """
### 💡 Tips
- **Auto-prompt**: Click **🔍 Analyze Video** to let AI describe your video, or enable **Auto-describe** for hands-free operation
- **Shorter videos** (≤8s) process fastest and produce best quality
- **Longer videos** (up to 5 min) use chunked processing with crossfade stitching
- **Lower resolution** videos (≤384px shortest side) are faster with equal quality
- **Seed = -1** produces random results each time
- **Higher guidance** (cfg) = stronger prompt adherence but may reduce naturalness
- Use **negative prompts** to exclude unwanted sounds (e.g., "music" for pure SFX)
"""

custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

.header-section {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    color: white;
}

.tab-nav button {
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border-radius: 8px 8px 0 0 !important;
}

.input-section, .output-section {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    background: #fafafa;
}

.generate-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    font-size: 18px !important;
    font-weight: bold !important;
    padding: 12px 32px !important;
    border-radius: 12px !important;
    border: none !important;
    min-height: 50px !important;
}

.generate-btn:hover {
    transform: scale(1.02);
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
}

.analyze-btn {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%) !important;
    color: white !important;
    font-weight: bold !important;
    border-radius: 8px !important;
    border: none !important;
}

.footer-section {
    text-align: center;
    padding: 16px;
    color: #888;
    font-size: 13px;
    border-top: 1px solid #eee;
    margin-top: 16px;
}

.gpu-info {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    color: white;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    text-align: center;
    margin: 8px 0;
}
"""

with gr.Blocks(css=custom_css, title="MMAudio — Audio Synthesis", theme=gr.themes.Soft()) as demo:

    gr.Markdown(HEADER_MD)

    with gr.Tabs() as tabs:
        # ─── VIDEO TO AUDIO TAB ──────────────────────────────────────────
        with gr.TabItem("🎬 Video → Audio", id=0):
            gr.Markdown("### Upload a video and generate synchronized audio")

            with gr.Row():
                with gr.Column(scale=1):
                    video_input = gr.Video(label="📹 Input Video", height=300)
                    prompt_v = gr.Textbox(
                        label="✏️ Prompt",
                        placeholder=
                        "Describe the sounds you want, or click 'Analyze Video' to auto-detect",
                        lines=2,
                    )
                    with gr.Row():
                        analyze_btn = gr.Button("🔍 Analyze Video",
                                                variant="secondary",
                                                scale=1,
                                                elem_classes=["analyze-btn"])
                        auto_describe_v = gr.Checkbox(
                            label="Auto-describe if prompt is empty",
                            value=True,
                            scale=1,
                        )
                    negative_prompt_v = gr.Textbox(
                        label="🚫 Negative Prompt",
                        value="music",
                        placeholder="Sounds to avoid",
                        lines=1,
                    )

                    with gr.Row():
                        seed_v = gr.Number(label="🎲 Seed (-1 = random)",
                                           value=-1,
                                           precision=0,
                                           minimum=-1)
                        duration_v = gr.Slider(label="⏱️ Duration (sec)",
                                               minimum=1,
                                               maximum=120,
                                               value=8,
                                               step=0.5)

                    with gr.Accordion("⚙️ Advanced Settings", open=False):
                        num_steps_v = gr.Slider(label="Inference Steps",
                                                minimum=1,
                                                maximum=100,
                                                value=25,
                                                step=1)
                        cfg_strength_v = gr.Slider(label="Guidance Strength (CFG)",
                                                   minimum=1.0,
                                                   maximum=15.0,
                                                   value=4.5,
                                                   step=0.5)
                        chunk_strategy_v = gr.Radio(
                            label="🧩 Long Video Strategy",
                            choices=[
                                "Chunked Processing (recommended for >8s)",
                                "Full Video (may OOM on long videos)"
                            ],
                            value="Chunked Processing (recommended for >8s)",
                            info=
                            "Chunked mode splits audio generation into segments with crossfade for stability"
                        )

                    generate_btn_v = gr.Button("🎵 Generate Audio",
                                               variant="primary",
                                               elem_classes=["generate-btn"])

                with gr.Column(scale=1):
                    video_output = gr.Video(label="🔊 Output Video with Audio", height=400)
                    gr.Markdown(TIPS_MD)

            analyze_btn.click(
                fn=analyze_video_for_prompt,
                inputs=[video_input, duration_v],
                outputs=[prompt_v],
            )

            generate_btn_v.click(
                fn=video_to_audio,
                inputs=[
                    video_input, prompt_v, negative_prompt_v, seed_v, num_steps_v, cfg_strength_v,
                    duration_v, chunk_strategy_v, auto_describe_v
                ],
                outputs=[video_output, prompt_v],
            )

            gr.Markdown("### 📚 Examples")
            gr.Examples(
                examples=[
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_beach.mp4',
                        'waves, seagulls', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_serpent.mp4',
                        '', 'music', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", True
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_seahorse.mp4',
                        'bubbles', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_india.mp4',
                        'Indian holy music', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_galloping.mp4',
                        'galloping', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_kraken.mp4',
                        'waves, storm', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/mochi_storm.mp4',
                        'storm', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/hunyuan_spring.mp4',
                        '', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", True
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/hunyuan_typing.mp4',
                        'typing', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", False
                    ],
                    [
                        'https://huggingface.co/hkchengrex/MMAudio/resolve/main/examples/sora_nyc.mp4',
                        '', '', 0, 25, 4.5, 10,
                        "Chunked Processing (recommended for >8s)", True
                    ],
                ],
                inputs=[
                    video_input, prompt_v, negative_prompt_v, seed_v, num_steps_v, cfg_strength_v,
                    duration_v, chunk_strategy_v, auto_describe_v
                ],
                outputs=[video_output, prompt_v],
                fn=video_to_audio,
                cache_examples=False,
            )

        # ─── TEXT TO AUDIO TAB ────────────────────────────────────────────
        with gr.TabItem("📝 Text → Audio", id=1):
            gr.Markdown("### Generate audio from a text description")

            with gr.Row():
                with gr.Column(scale=1):
                    prompt_t = gr.Textbox(
                        label="✏️ Prompt",
                        placeholder="Describe the audio (e.g., 'thunderstorm with heavy rain')",
                        lines=3,
                    )
                    negative_prompt_t = gr.Textbox(
                        label="🚫 Negative Prompt",
                        placeholder="Sounds to avoid",
                        lines=1,
                    )

                    with gr.Row():
                        seed_t = gr.Number(label="🎲 Seed (-1 = random)",
                                           value=-1,
                                           precision=0,
                                           minimum=-1)
                        duration_t = gr.Slider(label="⏱️ Duration (sec)",
                                               minimum=1,
                                               maximum=30,
                                               value=8,
                                               step=0.5)

                    with gr.Accordion("⚙️ Advanced Settings", open=False):
                        num_steps_t = gr.Slider(label="Inference Steps",
                                                minimum=1,
                                                maximum=100,
                                                value=25,
                                                step=1)
                        cfg_strength_t = gr.Slider(label="Guidance Strength (CFG)",
                                                   minimum=1.0,
                                                   maximum=15.0,
                                                   value=4.5,
                                                   step=0.5)

                    generate_btn_t = gr.Button("🎵 Generate Audio",
                                               variant="primary",
                                               elem_classes=["generate-btn"])

                with gr.Column(scale=1):
                    audio_output = gr.Audio(label="🔊 Generated Audio", type="filepath")

            generate_btn_t.click(
                fn=text_to_audio,
                inputs=[prompt_t, negative_prompt_t, seed_t, num_steps_t, cfg_strength_t,
                        duration_t],
                outputs=[audio_output],
            )

        # ─── IMAGE TO AUDIO TAB ──────────────────────────────────────────
        with gr.TabItem("🖼️ Image → Audio (experimental)", id=2):
            gr.Markdown("### Upload an image and generate matching audio")
            gr.Markdown(
                "> ⚠️ **Experimental feature.** Results may vary. "
                "Lower resolution images (≤384px) process faster with similar quality.")

            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(label="🖼️ Input Image", type='filepath', height=300)
                    prompt_i = gr.Textbox(
                        label="✏️ Prompt",
                        placeholder="Describe the sounds for this image",
                        lines=2,
                    )
                    negative_prompt_i = gr.Textbox(
                        label="🚫 Negative Prompt",
                        placeholder="Sounds to avoid",
                        lines=1,
                    )

                    with gr.Row():
                        seed_i = gr.Number(label="🎲 Seed (-1 = random)",
                                           value=-1,
                                           precision=0,
                                           minimum=-1)
                        duration_i = gr.Slider(label="⏱️ Duration (sec)",
                                               minimum=1,
                                               maximum=30,
                                               value=8,
                                               step=0.5)

                    with gr.Accordion("⚙️ Advanced Settings", open=False):
                        num_steps_i = gr.Slider(label="Inference Steps",
                                                minimum=1,
                                                maximum=100,
                                                value=25,
                                                step=1)
                        cfg_strength_i = gr.Slider(label="Guidance Strength (CFG)",
                                                   minimum=1.0,
                                                   maximum=15.0,
                                                   value=4.5,
                                                   step=0.5)

                    generate_btn_i = gr.Button("🎵 Generate Audio",
                                               variant="primary",
                                               elem_classes=["generate-btn"])

                with gr.Column(scale=1):
                    image_video_output = gr.Video(label="🔊 Output Video with Audio", height=400)

            generate_btn_i.click(
                fn=image_to_audio,
                inputs=[
                    image_input, prompt_i, negative_prompt_i, seed_i, num_steps_i, cfg_strength_i,
                    duration_i
                ],
                outputs=[image_video_output],
            )

    gr.Markdown("""
        <div class="footer-section">
            Built with ❤️ using <a href="https://github.com/hkchengrex/MMAudio">MMAudio</a>
            and <a href="https://gradio.app">Gradio</a> |
            Optimized for Google Colab GPU inference
        </div>
        """)


# ──────────────────────────────────────────────────────────────────────────────
# LAUNCH
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share',
                        action='store_true',
                        default=True,
                        help='Create a public shareable link')
    parser.add_argument('--no-share', dest='share', action='store_false',
                        help='Disable public sharing')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("🎵 MMAudio — Enhanced Gradio Interface")
    print("=" * 60)
    print(f"  Device:    {device}")
    print(f"  Dtype:     {dtype}")
    print(f"  Share:     {args.share}")
    print(f"  Port:      {args.port}")
    print(f"  Output:    {output_dir.resolve()}")
    if torch.cuda.is_available():
        print(f"  GPU:       {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:      {torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f} GB")
    print("=" * 60 + "\n")

    demo.queue(max_size=20).launch(
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(output_dir)],
        show_error=True,
        favicon_path=None,
    )
