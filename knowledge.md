# Project knowledge

MMAudio — generates synchronized audio from video and/or text inputs using multimodal joint training (flow matching + transformer). CVPR 2025 paper. Python 3.9+, PyTorch 2.5.1+.

## Quickstart
- Setup: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --upgrade`, then `pip install -e .`
- Demo (CLI): `python demo.py --duration=8 --video=<path> --prompt "your prompt"`
- Demo (Gradio): `python gradio_demo.py`
- Pretrained models auto-download on first run. Manual downloads at https://huggingface.co/hkchengrex/MMAudio/tree/main

## Training
- Feature extraction: `torchrun --standalone training/extract_video_training_latents.py` (multi-GPU with `--nproc_per_node=<n>`)
- Audio partitioning: `python training/partition_clips.py`
- Audio feature extraction: `torchrun --standalone training/extract_audio_training_latents.py`
- Train: `OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=2 train.py exp_id=exp_1 model=small_16k`
- Debug train: `OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=1 train.py exp_id=debug compile=False debug=True example_train=True batch_size=1`
- Config: `config/base_config.yaml`, `config/train_config.yaml`, `config/data/base.yaml`

## Evaluation
- Batch eval: `OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=4 batch_eval.py duration_s=8 dataset=vggsound model=small_16k num_workers=8`
- Eval config: `config/eval_config.yaml`, `config/eval_data/base.yaml`
- Quantitative metrics via separate repo: https://github.com/hkchengrex/av-benchmark

## Architecture
- `mmaudio/model/` — core model: transformer layers, flow matching, sequence config, embeddings
- `mmaudio/ext/` — external/pretrained components: VAE autoencoder, BigVGAN vocoder, Synchformer, CLIP, mel/STFT converters, rotary embeddings
- `mmaudio/data/` — datasets, data loading, feature extraction utilities
- `mmaudio/utils/` — logging, download helpers, distributed utils, video joining
- `mmaudio/runner.py` — training runner
- `mmaudio/sample.py` — sampling/inference logic
- `mmaudio/eval_utils.py` — evaluation utilities
- `config/` — Hydra YAML configs for training, eval, data paths, logging
- `training/` — scripts for feature extraction and data preparation
- `ext_weights/` — external pretrained weights (VAE, vocoder, Synchformer)
- `weights/` — MMAudio model weights

## Conventions
- Build system: Hatchling (`pyproject.toml`)
- Formatting: yapf (PEP8 based, indent=4, column_limit=100)
- Import sorting: isort (line_length=100)
- Config management: Hydra with YAML configs
- Distributed training: PyTorch DDP via `torchrun`
- Data format: TensorDict with MemoryMappedTensors for training features
- Only tested on Ubuntu (Linux)
- Default model: `large_44k_v2`
- Default audio duration: 8 seconds
- CLIP operates at 8 FPS, Synchformer at 25 FPS
- Inference ~6GB GPU memory in 16-bit mode
