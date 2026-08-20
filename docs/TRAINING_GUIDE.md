# Training Guide

This guide is the practical path for fine-tuning Kokoro-82M for Indonesian.

For deep debugging details, see `TROUBLESHOOTING.md`.
For architecture and compatibility notes, see `ARCHITECTURE.md`.

## 1) Prerequisites

### Hardware

| Hardware | Status | Notes |
|----------|--------|-------|
| NVIDIA (CUDA) | Recommended | Any GPU with 10GB+ VRAM. batch_size=4 works on 12GB. |
| AMD (ROCm) | Works with caveats | See [AMD ROCm Notes](TROUBLESHOOTING.md#amd-rocm-notes). |
| CPU only | Not practical | Training would take weeks. |

### System Dependencies

```bash
# Ubuntu/Debian
sudo apt-get install espeak-ng libsndfile1

# macOS
brew install espeak-ng libsndfile
```

Both are mandatory. `espeak-ng` drives the IPA phonemization (`misaki`). `libsndfile` is required by `soundfile` for WAV I/O.

### Python Environment

- Python: **3.10–3.12** (the `spacy` dependency only ships wheels up to cp312).
  The repo pins `3.12` in `.python-version` so `uv` picks a working interpreter.
- Package manager: `uv`

This repo uses **git submodules** (`kokoro/` and `StyleTTS2/`). Clone with
`--recurse-submodules` or those directories will be empty:

```bash
git clone --recurse-submodules https://github.com/snowfluke/kukuru-tts
cd kukuru-tts
uv sync
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

The training environment for StyleTTS2 is separate and uses a venv:

```bash
pip install torch torchaudio  # match your CUDA/ROCm version
pip install accelerate transformers
pip install librosa soundfile pyyaml tensorboard
pip install munch phonemizer huggingface_hub
pip install Cython  # required to build monotonic_align
```

## 2) Prepare Dataset

Create file lists in StyleTTS2 format:

`path/to/audio.wav|IPA phoneme string|speaker_id`

The third column must be an **integer**, not a name — `meldataset.py` calls
`int()` on it and dies on the first batch otherwise.
`prepare_training.py prepare` assigns the ids and prints the mapping.

Requirements:
- WAV, mono, 24kHz, 16-bit
- Typical clip duration: 2–30s
- Keep phoneme strings compatible with Kokoro symbols (see [Phoneme Compatibility](ARCHITECTURE.md#indonesian-phoneme-compatibility))

Indonesian G2P example:

```python
from misaki import espeak

g2p = espeak.EspeakG2P(language='id')
phonemes, _ = g2p(text)
```

Before phonemizing a full dataset, read "Measured espeak-ng behavior" in
`ARCHITECTURE.md` — espeak's e-pepet/e-taling handling is heuristic and its
conventions (ç for sy, single-char ʧ/ʤ) are what your model will learn.

Use:
- `scripts/prepare_dataset.py`
- `scripts/prepare_training.py`

### Starting from a HuggingFace dataset

`scripts/prepare_hf_dataset.py` ingests a HuggingFace parquet audio dataset
directly, skipping the Polly-specific `transcribe`/`filter`/`cluster` stages
(those need `mlx-whisper`, which is Apple-Silicon only). It downloads the
shards, decodes the audio, resamples to 24 kHz mono PCM_16, and writes
`dataset/speakers.jsonl` — the input `prepare_dataset.py format` expects.

```bash
uv sync --extra dataset
uv run python scripts/prepare_hf_dataset.py extract --limit 20   # smoke test
uv run python scripts/prepare_hf_dataset.py extract              # full run
uv run --extra whisper python scripts/prepare_hf_dataset.py transcribe
uv run python scripts/prepare_hf_dataset.py build
uv run python scripts/prepare_dataset.py format
```

If Whisper runs on a server instead of locally, use `transcribe-api` against
any OpenAI-compatible `/audio/transcriptions` endpoint. It is a drop-in
replacement for the `transcribe` step and writes the same file:

```bash
export KUKURU_WHISPER_URL=https://your-host/openai
export KUKURU_WHISPER_KEY=your-token
export KUKURU_WHISPER_MODEL=whisper/large-v3
uv run python scripts/prepare_hf_dataset.py transcribe-api --concurrency 8
```

It requests `verbose_json` so `build --min-logprob` can filter on Whisper's
per-segment confidence, and falls back to plain `json` on servers that reject
it (those clips then pass the confidence filter rather than being dropped).
Failed clips are retried with backoff and, because the step is resumable,
re-running the command picks up whatever is still missing.

Because the WAVs already land at 24 kHz in `dataset/audio/<speaker>/`,
`format` skips its ffmpeg pass and only runs G2P.

The `transcribe` step re-runs Whisper locally with an `initial_prompt` seeded
with the source's proper nouns. It is optional but strongly recommended: many
public Indonesian TTS datasets ship Whisper transcripts with systematic
errors, and unlike ASR training, wrong text poisons TTS directly — the model
learns the wrong text-to-sound mapping. Pass `--use-original-text` to `build`
to keep the shipped transcripts anyway.

## 3) Prepare Base Weights

Convert Kokoro HuggingFace weights into StyleTTS2-compatible checkpoint format:

```python
import torch

raw = torch.load('kokoro-v1_0.pth', weights_only=False)

def strip_prefix(state_dict):
    return {k.replace('module.', ''): v for k, v in state_dict.items()}

net = {
    'bert': strip_prefix(raw['bert']),
    'bert_encoder': strip_prefix(raw['bert_encoder']),
    'predictor': strip_prefix(raw['predictor']),
    'text_encoder': strip_prefix(raw['text_encoder']),
    'decoder': strip_prefix(raw['decoder']),
}
torch.save({'net': net}, 'kokoro_base.pth')
```

Set `load_only_params: true` in the config so StyleTTS2 uses `strict=False` when loading — this silently ignores missing keys for components not present in Kokoro (diffusion network, SLM discriminator).

## 4) Symbol Mapping (Critical)

StyleTTS2 default token indices do not match Kokoro token indices.

Required:
- `StyleTTS2/text_utils.py` must import from `kokoro_symbols.py`
- `kokoro_symbols.py` must contain the 178-token Kokoro mapping

Verify:

```python
from kokoro_symbols import symbols, dicts, TextCleaner
assert len(symbols) == 178
tc = TextCleaner()
assert dicts['ɲ'] == 114  # ny (as in "nyanyi")
assert dicts['ŋ'] == 112  # ng (as in "bunga")
assert dicts['ə'] == 83   # e pepet (as in "tenang")
```

Without this, training appears to run but token embeddings are silently wrong.

## 5) StyleTTS2 Environment

`StyleTTS2/` is a patched submodule with required fixes already included.

You still need utility models:
- `Utils/JDC/bst.t7`
- `Utils/ASR/config.yml` and `Utils/ASR/epoch_00080.pth`
- `Utils/PLBERT/*`

Build monotonic alignment extension:

```bash
cd StyleTTS2
git clone https://github.com/resemble-ai/monotonic_align.git
uv pip install Cython setuptools
rm -f monotonic_align/monotonic_align/*.c   # see below
uv pip install --no-deps --no-build-isolation ./monotonic_align
```

Two things differ from that repo's own README, and both fail confusingly:

- **Install it, don't just `build_ext --inplace`.** The clone creates a
  `monotonic_align/` directory that has no `__init__.py` and shadows the real
  package nested inside it, so `from monotonic_align import maximum_path`
  resolves to the wrapper directory and raises `ImportError: cannot import
  name 'maximum_path' ... (unknown location)`.
- **Delete the checked-in `.c` files first** if you are on numpy >= 2. They
  were generated by an older Cython against numpy 1.x and reference
  `PyArray_Descr` fields that no longer exist, so gcc fails with
  `error: 'PyArray_Descr' {aka 'struct ...'}`. `setup.py` runs `cythonize()`
  over the `.pyx` sources, so removing the stale `.c` files makes it
  regenerate them correctly.

If you rebuild numpy or torch afterwards, rebuild this extension too — a
mismatch surfaces at import time as `numpy.core.multiarray failed to import`.

Verify with the repo's own check:

```bash
uv run --with pytest --with pyyaml python -m pytest checks/test_monotonic_align.py -q
```

## 6) Configure Training

Primary config: `configs/config_indonesian_ft.yml`

### Critical: Top-Level vs Nested Parameters

`train_first.py` reads critical parameters from the **top level** of the YAML, not from the nested `training:` block:

```python
# These read from TOP LEVEL — not from training:
batch_size = config.get("batch_size", 10)
epochs = config.get("epochs_1st", 200)
saving_epoch = config.get("save_freq", 2)
pretrained_model = config["pretrained_model"]
load_only_params = config.get("load_only_params", True)
```

If you put these only inside `training:`, they will be silently ignored and defaults will be used. Always set them at the top level.

### Important Stage 2 Settings

```yaml
second_stage_load_pretrained: false  # load from first_stage.pth (recommended)
joint_epoch: 3                       # start adversarial training at epoch 3
lambda_slm: 1.0                      # enable SLM adversarial loss
```

See `TROUBLESHOOTING.md` for why these values matter.

## 7) Smoke Test

Before long runs, verify each component:

1. **Symbol map:** loads and has length 178 (see step 4)
2. **Model loads:** no size mismatch errors (missing keys for diffusion/SLM are expected)
3. **Forward + backward pass:** all losses are finite (not NaN or inf)
4. **Run 2 training steps** and Ctrl+C after confirming non-NaN losses

Healthy first-step losses (approximate):

| Loss | Expected range |
|------|---------------|
| Mel Loss | 0.8–1.5 (drops fast) |
| Gen Loss | 3–6 |
| Disc Loss | 4–6 |
| Mono Loss | 0.01–0.1 |
| S2S Loss | 1–6 (drops over epochs) |
| SLM Loss | 1–3 |

Any NaN in Mel Loss is a red flag — most likely a symbol mapping problem.

## 8) Stage 1 Training

Run from `StyleTTS2/`:

```bash
accelerate launch train_first.py --config_path ../configs/config_indonesian_ft.yml
```

### Loss interpretation

| Loss | What it means | Healthy trend |
|------|--------------|---------------|
| Mel Loss | Mel spectrogram reconstruction | 0.8 → 0.25 over 10 epochs |
| Gen Loss | GAN generator vs discriminator | Stable 2.5–3.5 |
| Disc Loss | GAN discriminator | Stable 3.8–4.2 |
| Mono Loss | Monotonic alignment quality | < 0.05 — lower is better |
| S2S Loss | Sequence-to-sequence alignment | Declining over time |
| SLM Loss | WavLM feature matching | Stable or slowly declining |

If Mel Loss plateaus above 0.4 after several epochs, check data quality, phoneme mapping, or learning rate.

Checkpoints saved in `StyleTTS2/logs/<run>/`.

![Stage 1 TensorBoard](images/tensorboard_stage1.png)

## 9) Stage 2 Training

Run from `StyleTTS2/`:

```bash
accelerate launch train_second.py --config_path ../configs/config_indonesian_ft.yml
```

### Loss interpretation

| Loss | What it means | Healthy trend |
|------|--------------|---------------|
| Mel Loss | Mel reconstruction with predicted prosody | ~0.43 at start, declining to ~0.25 |
| Dur Loss | Duration prediction accuracy | 1.3 → 0.9 over 10 epochs |
| CE Loss | Alignment cross-entropy | 0.18 → 0.05 |
| Norm Loss | Energy prediction | 3.0 → 0.8 (noisy) |
| F0 Loss | Pitch contour prediction | 4.1 → 1.8 over 10 epochs |
| Gen/Disc Loss | GAN discriminator losses | Activate at `joint_epoch`, stable ~2–4 |
| SLM Loss | WavLM adversarial loss | Activate at `joint_epoch`, stable ~1–3 |

**Key indicator:** Stage 2 Mel loss should start at **~0.43** (pretrained weights loaded correctly), not **~7.5–8.0** (random initialization). If you see Mel loss starting above 2.0, see `TROUBLESHOOTING.md`.

![Stage 2 TensorBoard](images/tensorboard_stage2-try2.png)

## 10) Extract Voicepack and Test Inference

Extract:

```bash
python scripts/extract_voicepack.py \
  --model StyleTTS2/logs/kukuru-tts/epoch_2nd_00009.pth \
  --audio-dir path/to/audio \
  --output voices/awal.pt
```

Convert/test inference:

```bash
python scripts/test_inference.py \
  --checkpoint StyleTTS2/logs/kukuru-tts/epoch_2nd_00009.pth \
  --voicepack voices/awal.pt \
  --output-dir test_output/
```

## 11) Quick Checklist

- [ ] System dependencies installed (espeak-ng, libsndfile)
- [ ] Dataset lists are valid
- [ ] Symbol mapping is Kokoro-compatible (178 tokens)
- [ ] Base weights converted
- [ ] Utility models downloaded
- [ ] Config uses top-level keys (not nested `training:` block)
- [ ] Smoke test passes with finite losses
- [ ] Stage 1 completes and checkpoints save
- [ ] Stage 2 starts from trained weights (Mel ~0.43, not ~7.5)
- [ ] Voicepack extraction succeeds
- [ ] Inference audio is intelligible