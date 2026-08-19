# Training on an ASUS Ascent GX10 (NVIDIA GB10)

Notes for moving a run off a workstation GPU onto a GB10 Grace Blackwell box.

For the platform-independent steps, use `TRAINING_GUIDE.md`.
Prove the pipeline works on your existing GPU first — see "Migration order".

## Why this platform helps (and where it does not)

| Property | Value | Consequence for this recipe |
|---|---|---|
| Unified memory | 128 GB LPDDR5x, CPU+GPU coherent | The real win. `batch_size` stops being a constraint. |
| Memory bandwidth | 273 GB/s | **Lower than a discrete RTX 3070's ~400+ GB/s.** |
| GPU | Blackwell, 5th-gen tensor cores | Much stronger compute than the bandwidth figure suggests |
| CPU | 20-core Arm v9.2-A | **aarch64, not x86_64** — see below |
| OS | NVIDIA DGX OS (Ubuntu-based) | `apt` works; NGC containers are first-class |

The counterintuitive part: per byte moved, GB10 is not faster than a decent
discrete GPU. It wins here because 8 GB of VRAM forces `batch_size: 2` on
13-second clips (~1074 mel frames each), and tiny batches leave the GPU idle.
128 GB removes that entirely.

Sources: [ASUS tech specs](https://www.asus.com/networking-iot-servers/desktop-ai-supercomputer/ultra-small-ai-supercomputers/asus-ascent-gx10/techspec/),
[StorageReview](https://www.storagereview.com/review/asus-ascent-gx10-review).

## The blocker: this repo's lockfile will not run there

`uv.lock` resolves `torch 2.6.0+cu124`. That build **will not drive a GB10**:

- Blackwell needs **CUDA 12.8 or newer**. A cu124 build does not carry the
  required GPU architecture and will fail to see the device.
- `aarch64 + CUDA` wheels are not what PyPI serves by default for that version.

Do not try to reproduce the venv from `uv.lock` on the GX10. Use a container:

```bash
docker run --gpus all -it --rm \
  -v /path/to/kukuru-tts:/workspace/kukuru-tts \
  -v /path/to/dataset:/workspace/dataset \
  nvcr.io/nvidia/pytorch:<tag>-py3
```

Pick a tag recent enough to ship CUDA 12.8+ and Blackwell support. Inside it,
install only the pure-Python pieces this recipe needs (`misaki`, `soundfile`,
`librosa`, `munch`, `pyyaml`, `tensorboard`) and let the container own
`torch`/`torchaudio`. Never `pip install torch` inside an NGC container — it
replaces the tuned build with a generic one.

## Rebuild the native pieces on aarch64

Two things are compiled and do not transfer:

**`monotonic_align`** — rebuild exactly as `TRAINING_GUIDE.md` describes,
including deleting the stale `.c` files first (they are Cythonized against
numpy 1.x and fail to compile on numpy 2):

```bash
cd StyleTTS2
rm -rf monotonic_align
git clone https://github.com/resemble-ai/monotonic_align.git
pip install Cython setuptools
rm -f monotonic_align/monotonic_align/*.c
pip install --no-deps --no-build-isolation ./monotonic_align
python -m pytest ../checks/test_monotonic_align.py -q   # must pass
```

**`espeak-ng`** — `apt-get install espeak-ng libsndfile1`. If `espeakng-loader`
misbehaves, apply the symlink fix in `TROUBLESHOOTING.md`, adjusting the path
for `aarch64-linux-gnu`.

## Config changes

| Key | Workstation value | GX10 | Why |
|---|---|---|---|
| `batch_size` | 2–4 (8 GB VRAM) | **16–24** | 128 GB is loose; measure before pushing to 32 |
| `num_workers` | 24 | **16** | 20-core CPU |
| precision | fp32 | fp32 first, then try BF16 | See below |

**On precision:** `TROUBLESHOOTING.md` warns against fp16, but that warning
came from MIOpen on ROCm. BF16 on Blackwell is a different proposition — same
exponent range as fp32, so it does not carry fp16's overflow failure mode, and
the tensor cores are built for it. Worth trying *after* a clean fp32 baseline,
never as the first run.

**On batch size and learning rate:** `lr: 0.0001` was tuned for small batches.
Raising `batch_size` past ~16 without watching the loss curve is how runs go
quietly wrong. The check that matters is unchanged: **Stage 2 mel loss must
start near 0.43**, not above 2.0.

## Migration order

Do not debug a new pipeline and a new platform at once.

1. On the existing GPU: finish `build` -> `format` -> `prepare_training.py
   prepare` -> `verify`.
2. On the existing GPU: run the 2-step smoke test from `TRAINING_GUIDE.md`
   section 7. Confirm losses are finite. This is cheap and catches nearly all
   configuration errors.
3. Only then copy to the GX10: `dataset/audio/`, `training/train_list.txt`,
   `training/val_list.txt`, `training/OOD_texts.txt`,
   `training/kokoro_base.pth`, `training/config.json`, and `configs/`.
   The dataset is ~2.8 GB of WAV plus a ~330 MB checkpoint.
4. On the GX10: rebuild native pieces, re-run `verify`, re-run the smoke test,
   then start Stage 1.

## Before committing to a long run

Time the first epoch and multiply, rather than trusting any estimate. The only
measured reference in this repo is an AMD 8060S at 4.8 h/epoch on 11,551 clips
(`TROUBLESHOOTING.md`); note that the same section's "~105 seconds per
training step" is inconsistent with that figure, so treat the per-step number
as unreliable.

## Worth doing before any of this

Clips here average 13.4 s (p95 14.9 s), well above the 3–10 s most TTS recipes
use, and the source segmentation chased a duration target rather than sentence
boundaries — some clips begin mid-phrase. Re-segmenting cuts training time
roughly in half *and* improves quality. That change outweighs the choice of
hardware.
