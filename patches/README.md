# Submodule patches

Local changes to the `StyleTTS2/` submodule, kept here because that submodule
points at `semidark/StyleTTS2` — an upstream this repo cannot push to. Without
these files the changes disappear on a fresh `git submodule update`.

Apply after initializing submodules:

```bash
cd StyleTTS2
git apply ../patches/*.patch
```

Check they are still applicable after a submodule bump:

```bash
cd StyleTTS2 && git apply --check ../patches/*.patch
```

The durable fix is to fork `semidark/StyleTTS2` (and `semidark/kokoro`) into
your own account, land these there, and repoint `.gitmodules`.

## styletts2-indonesian-tensorboard.patch

`kokoro_tb_utils.py` generates the audio previews written to TensorBoard, and
it was still German — inherited from the fork this repo descends from.

- `TEST_SENTENCES` were German; replaced with the eight Indonesian phonetic
  sentences from `scripts/test_inference.py`, which the file's own comment
  already claimed to match. Each targets one feature (ɲ/ŋ, ʧ/ʤ, glottal stop,
  ɛ vs ə, r, ç/x, prosody, numbers).
- G2P ran as `EspeakG2P(language="de")`. Indonesian text through German G2P
  makes the previews useless for judging progress.
- Dropped a German-specific `ʏ → y` fixup. Indonesian emits nothing outside
  Kokoro's vocab (see `docs/ARCHITECTURE.md`), so rewriting symbols there
  would only mask a real G2P regression.
- Logs the decoder's peak amplitude when it exceeds full scale. TensorBoard's
  WAV encoder clips silently ("audio amplitude out of range, auto clipped"),
  which makes previews sound worse than the model is. A peak near 1.x is
  normal; a large one means style vectors have blown up.

## Known gap: kokoro `LANG_CODES`

Not patched here because it needs a decision, not a diff. `kokoro/kokoro/pipeline.py`
has no Indonesian entry in `LANG_CODES` (it still carries `d='de'`), so
`KPipeline(lang_code='id')` fails. Adding `id='id'` is enough — the generic
espeak branch handles the rest — but inference is where it bites, not training.
