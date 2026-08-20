# Runbook: dataset ready -> trained voice

Command sequence with the traps that cost hours if hit. For the reasoning
behind each stage, use `TRAINING_GUIDE.md`.

Everything in phases 2-3 runs **from inside `StyleTTS2/`**. The config paths
are relative to that directory.

## Phase 0 — dataset (skip if `training/train_list.txt` exists)

```bash
uv run python scripts/prepare_hf_dataset.py extract
uv run python scripts/prepare_hf_dataset.py transcribe-api --concurrency 8
uv run python scripts/prepare_hf_dataset.py build
uv run python scripts/prepare_dataset.py format
uv run python scripts/prepare_training.py prepare
```

## Phase 1 — pre-flight

```bash
# 1. Submodules + local patches (patches are lost on every submodule update)
git submodule update --init --recursive
cd StyleTTS2 && git apply ../patches/*.patch && cd ..

# 2. Base weights (skips if training/kokoro_base.pth already exists)
uv run python scripts/prepare_training.py convert-weights

# 3. Integrity
uv run python scripts/prepare_training.py verify
uv run --with pytest --with pyyaml python -m pytest checks/ -q
```

`verify` only samples the first 10 entries for unknown symbols. To check the
whole corpus:

```bash
uv run python -c "
import json
vocab = json.load(open('training/config.json'))['vocab']
bad = {c for f in ['training/train_list.txt','training/val_list.txt']
         for l in open(f) for c in l.split('|')[1] if c not in vocab}
print('unknown symbols:', bad or 'none')"
```

### Set `batch_size` to fit the GPU

`configs/config_indonesian_ft.yml` ships `batch_size: 12`. Clips here average
~1074 mel frames, so that needs roughly 24GB. Measured: **batch_size 2 peaks
at ~7.9GB**. Set it before starting, and remember the top-level key is the one
that counts — the `training:` block is dead config.

### Smoke test first

```bash
cd StyleTTS2
accelerate launch --num_processes 1 --mixed_precision no \
  train_first.py --config_path ../configs/config_smoke.yml
```

`config_smoke.yml` runs a 2% subset at `batch_size 2` with `log_interval 1`.
Watch `logs/smoke/train.log` — **not** stdout, which is block-buffered and can
sit empty for minutes while training is fine.

Healthy first steps: Mel 0.8-1.5 falling, Mono < 0.1, SLM 1-3. Gen/Disc spike
enormously on step 1 and settle by step 2 — that is normal GAN warm-up.
**Any NaN in Mel Loss means the symbol map is wrong**, not the learning rate.
Kill it once losses look sane.

## Phase 2 — Stage 1

```bash
cd StyleTTS2
accelerate launch --num_processes 1 --mixed_precision no \
  train_first.py --config_path ../configs/config_indonesian_ft.yml
```

Monitor in another shell:

```bash
uv run tensorboard --logdir StyleTTS2/logs/kukuru-tts
```

Per-epoch checkpoints land in `logs/kukuru-tts/epoch_1st_000NN.pth`.

> **Trap:** `first_stage.pth` is written **only after every epoch finishes**
> (`train_first.py:584`, outside the epoch loop). Interrupt Stage 1 early and
> Stage 2 has nothing to load. If you must stop early, promote a checkpoint
> by hand:
>
> ```bash
> cp logs/kukuru-tts/epoch_1st_00009.pth logs/kukuru-tts/first_stage.pth
> ```

## Phase 3 — Stage 2

```bash
cd StyleTTS2
accelerate launch --num_processes 1 --mixed_precision no \
  train_second.py --config_path ../configs/config_indonesian_ft.yml
```

Stage 2 reads `first_stage.pth` from **`log_dir`**, so it must use the same
`log_dir` as Stage 1 (`train_second.py:164`). Do not point it at a fresh
directory.

> **The one number that matters:** Stage 2 mel loss must start near **0.43**.
> If it starts above 2.0 the pretrained weights did not load and you are
> training from random init — kill it immediately and see `TROUBLESHOOTING.md`
> rather than waiting for it to improve.

Outputs: `logs/kukuru-tts/epoch_2nd_000NN.pth`.

## Phase 4 — voicepack and inference

```bash
uv run python scripts/extract_voicepack.py \
  --model StyleTTS2/logs/kukuru-tts/epoch_2nd_00009.pth \
  --style-encoder-model StyleTTS2/logs/kukuru-tts/epoch_1st_00009.pth \
  --audio-dir dataset/audio/<speaker> \
  --output voices/<name>.pt
```

Passing both checkpoints is the recommended path: timbre comes from Stage 1's
`style_encoder`, prosody from Stage 2's `predictor_encoder`. Expect a
`[510, 1, 256]` tensor.

```bash
uv run python scripts/test_inference.py \
  --checkpoint StyleTTS2/logs/kukuru-tts/epoch_2nd_00009.pth \
  --voicepack voices/<name>.pt \
  --output-dir test_output/
```

> **Known blocker:** `kokoro/kokoro/pipeline.py` has no Indonesian entry in
> `LANG_CODES`, so `KPipeline(lang_code='id')` asserts. Adding `id='id'` is
> enough — the generic espeak branch handles the rest — but the submodule
> points at an upstream this repo cannot push to. See `patches/README.md`.

Whatever you do, **inference G2P must match training G2P** (`misaki` +
`EspeakG2P(language='id')`). A different G2P produces garbage from a good model.

## Quick reference

| Want | Run |
|---|---|
| Watch losses | `tail -f StyleTTS2/logs/kukuru-tts/train.log` |
| Watch curves + audio | `uv run tensorboard --logdir StyleTTS2/logs/kukuru-tts` |
| GPU headroom | `watch -n2 nvidia-smi` |
| Resume transcription | re-run the same `transcribe-api` command |
