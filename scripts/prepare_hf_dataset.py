#!/usr/bin/env python3
"""
Kokoro Indonesian: Ingest a HuggingFace TTS Dataset
====================================================
Converts a HuggingFace audio dataset into the intermediate format that
`prepare_dataset.py format` consumes (`dataset/speakers.jsonl` + WAVs already
at Kokoro's 24 kHz spec), skipping the Polly-specific transcribe/filter/cluster
stages entirely.

Defaults target X-lord/Dataset-Text-To-Speech-Indonesia (16.4h, single narrator,
audiobook "Ronggeng Dukuh Paruk"), whose shipped Whisper transcripts contain
systematic errors ("duku paruk" for "Dukuh Paruk", "ronging" for "ronggeng").
The `transcribe` step re-runs Whisper locally to fix them; skipping it trains
the model on wrong text->audio pairs.

Usage:
    # Step 1: download shards, decode, resample to 24kHz mono WAV
    uv run --extra dataset python scripts/prepare_hf_dataset.py extract

    # Smoke test on 20 clips first
    uv run --extra dataset python scripts/prepare_hf_dataset.py extract --limit 20

    # Step 2 (recommended): re-transcribe. Either locally...
    uv run --extra dataset --extra whisper python scripts/prepare_hf_dataset.py transcribe

    # ...or against a remote OpenAI-compatible Whisper server
    uv run --extra dataset python scripts/prepare_hf_dataset.py transcribe-api \\
        --url http://your-server:8000/v1 --concurrency 8

    # Step 3: filter and write speakers.jsonl
    uv run --extra dataset python scripts/prepare_hf_dataset.py build

    # Then hand off to the existing pipeline (G2P + metadata.csv + phonemes.csv):
    uv run python scripts/prepare_dataset.py format
"""

import argparse
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

# ── Source dataset ───────────────────────────────────────────────────────────

HF_REPO = "X-lord/Dataset-Text-To-Speech-Indonesia"
HF_SHARDS = [f"data/train-0000{i}-of-00006.parquet" for i in range(6)]
DEFAULT_SPEAKER = "ronggeng"

# ── Paths ────────────────────────────────────────────────────────────────────

DATASET_DIR = Path("./dataset")
AUDIO_DIR = DATASET_DIR / "audio"
EXTRACT_FILE = DATASET_DIR / "hf_extract.jsonl"
RETRANSCRIBE_FILE = DATASET_DIR / "hf_retranscribe.jsonl"
SPEAKERS_FILE = DATASET_DIR / "speakers.jsonl"

# ── Audio target (must match configs/config_indonesian_ft.yml) ───────────────

TARGET_SR = 24000

# ── Filtering thresholds (mirrors prepare_dataset.py) ────────────────────────

MIN_DURATION_S = 2.0
MAX_DURATION_S = 30.0
MIN_WORDS = 3

# ── Whisper ──────────────────────────────────────────────────────────────────

WHISPER_MODEL = "large-v3"

# Remote OpenAI-compatible transcription endpoint (POST {url}/audio/transcriptions)
WHISPER_API_URL = os.environ.get("KUKURU_WHISPER_URL", "")
WHISPER_API_MODEL = os.environ.get("KUKURU_WHISPER_MODEL", "whisper-1")
WHISPER_API_KEY = os.environ.get("KUKURU_WHISPER_KEY") or os.environ.get(
    "OPENAI_API_KEY", ""
)

# Proper nouns from the source audiobook. Without these Whisper mangles them
# the same way the shipped transcripts do.
WHISPER_PROMPT = (
    "Ronggeng Dukuh Paruk, karya Ahmad Tohari. Tokohnya Srintil, Rasus, "
    "Sakarya, Kartareja, Nyai Kartareja, Sakum, Warta, Darsun, calung, "
    "ronggeng, bukak klambu, Kopral Pujo, Sersan Slamet."
)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Extract
# ─────────────────────────────────────────────────────────────────────────────


def cmd_extract(speaker: str, limit: int | None, repo: str):
    """Download parquet shards, decode audio, resample to 24kHz mono WAV."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    from huggingface_hub import hf_hub_download

    out_dir = AUDIO_DIR / speaker
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resume: collect hashes already extracted
    done = set()
    if EXTRACT_FILE.exists():
        with open(EXTRACT_FILE) as f:
            for line in f:
                done.add(json.loads(line)["hash"])
    if done:
        print(f"Resuming — {len(done):,} clips already extracted.")

    index = 0
    written = 0
    skipped = 0
    errors = 0
    resampled = 0

    with open(EXTRACT_FILE, "a") as out:
        for shard in HF_SHARDS:
            print(f"\nFetching {shard} ...")
            local = hf_hub_download(repo, shard, repo_type="dataset")
            pf = pq.ParquetFile(local)

            # iter_batches keeps peak memory bounded — a shard holds ~370MB of
            # audio bytes and reading it whole is what makes naive scripts OOM.
            bar = tqdm(total=pf.metadata.num_rows, unit="clip", desc=Path(shard).stem)
            for batch in pf.iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    # The dataset's own segment_NNN.wav names restart per shard,
                    # so they are not unique. Use a global running index instead.
                    name = f"seg_{index:05d}"
                    index += 1
                    bar.update(1)

                    if limit is not None and written + skipped >= limit:
                        continue
                    if name in done:
                        skipped += 1
                        continue

                    try:
                        raw = row["audio"]["bytes"]
                        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")

                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)

                        if sr != TARGET_SR:
                            audio = soxr.resample(audio, sr, TARGET_SR, quality="VHQ")
                            resampled += 1

                        # Resampling can overshoot slightly past full scale;
                        # clip before the int16 cast so it wraps instead of pops.
                        np.clip(audio, -1.0, 1.0, out=audio)

                        wav_path = out_dir / f"{name}.wav"
                        sf.write(wav_path, audio, TARGET_SR, subtype="PCM_16")

                        entry = {
                            "hash": name,
                            "path": str(wav_path),
                            "text": (row.get("text") or "").strip(),
                            "duration": round(len(audio) / TARGET_SR, 3),
                            "speaker": speaker,
                            "source_sr": sr,
                        }
                        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        out.flush()
                        written += 1

                    except Exception as e:
                        tqdm.write(f"ERROR {name}: {e}")
                        errors += 1

            bar.close()
            if limit is not None and written + skipped >= limit:
                print(f"Reached --limit {limit}, stopping.")
                break

    print(f"\nExtracted: {written:,}  Skipped (done): {skipped:,}  Errors: {errors}")
    print(f"Resampled to {TARGET_SR} Hz: {resampled:,}")
    print(f"  WAVs  -> {out_dir}/")
    print(f"  Index -> {EXTRACT_FILE}")
    print("\nNext: transcribe (recommended) or build")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Re-transcribe
# ─────────────────────────────────────────────────────────────────────────────


def cmd_transcribe(model_size: str, device: str, compute_type: str, prompt: str):
    """Re-transcribe extracted WAVs with faster-whisper. Resumable."""
    from faster_whisper import WhisperModel

    if not EXTRACT_FILE.exists():
        print(f"No {EXTRACT_FILE} found. Run: extract first.")
        sys.exit(1)

    entries = [json.loads(l) for l in open(EXTRACT_FILE)]

    done = set()
    if RETRANSCRIBE_FILE.exists():
        with open(RETRANSCRIBE_FILE) as f:
            for line in f:
                done.add(json.loads(line)["hash"])

    pending = [e for e in entries if e["hash"] not in done]
    print(f"Total: {len(entries):,}  Done: {len(done):,}  Pending: {len(pending):,}")
    if not pending:
        print("Nothing to do.")
        return

    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    print(f"Loading faster-whisper {model_size} on {device} ({compute_type}) ...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    errors = 0
    with open(RETRANSCRIBE_FILE, "a") as out:
        for entry in tqdm(pending, unit="clip", desc="Transcribing"):
            try:
                segments, info = model.transcribe(
                    entry["path"],
                    language="id",
                    initial_prompt=prompt,
                    beam_size=5,
                    vad_filter=False,
                )
                segments = list(segments)
                text = " ".join(s.text.strip() for s in segments).strip()
                avg_logprob = (
                    sum(s.avg_logprob for s in segments) / len(segments)
                    if segments
                    else -9.0
                )
                no_speech = (
                    sum(s.no_speech_prob for s in segments) / len(segments)
                    if segments
                    else 1.0
                )

                out.write(
                    json.dumps(
                        {
                            "hash": entry["hash"],
                            "text": text,
                            "avg_logprob": round(avg_logprob, 4),
                            "no_speech_prob": round(no_speech, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out.flush()

            except Exception as e:
                tqdm.write(f"ERROR {entry['hash']}: {e}")
                errors += 1

    print(f"\nDone. Errors: {errors}")
    print(f"  -> {RETRANSCRIBE_FILE}")
    print("\nNext: build")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2b: Re-transcribe via a remote OpenAI-compatible endpoint
# ─────────────────────────────────────────────────────────────────────────────


def _post_transcription(session, endpoint, headers, model, prompt, path, timeout):
    """One transcription request. Returns (text, avg_logprob, no_speech_prob)."""
    # verbose_json carries per-segment confidences, which `build --min-logprob`
    # uses to drop bad clips. Servers that only implement plain json still work;
    # we fall back and let those clips through on confidence.
    for response_format in ("verbose_json", "json"):
        data = {"model": model, "language": "id", "response_format": response_format}
        if prompt:
            data["prompt"] = prompt

        with open(path, "rb") as fh:
            files = {"file": (Path(path).name, fh, "audio/wav")}
            r = session.post(
                endpoint, files=files, data=data, headers=headers, timeout=timeout
            )

        if r.status_code == 400 and response_format == "verbose_json":
            continue  # server rejects verbose_json — retry as plain json
        r.raise_for_status()

        payload = r.json()
        text = (payload.get("text") or "").strip()
        segments = payload.get("segments") or []

        logprobs = [s["avg_logprob"] for s in segments if "avg_logprob" in s]
        nospeech = [s["no_speech_prob"] for s in segments if "no_speech_prob" in s]
        # No confidences reported -> 0.0 passes any sane --min-logprob threshold
        # rather than silently discarding the whole dataset.
        avg_logprob = sum(logprobs) / len(logprobs) if logprobs else 0.0
        no_speech = sum(nospeech) / len(nospeech) if nospeech else 0.0
        return text, round(avg_logprob, 4), round(no_speech, 4)

    raise RuntimeError("server rejected both verbose_json and json")


def cmd_transcribe_api(url, model, api_key, prompt, concurrency, timeout, retries):
    """Re-transcribe extracted WAVs against a remote Whisper server. Resumable."""
    import requests

    if not url:
        print("ERROR: no endpoint. Pass --url or set KUKURU_WHISPER_URL.")
        print("  e.g. --url http://your-server:8000/v1")
        sys.exit(1)

    if not EXTRACT_FILE.exists():
        print(f"No {EXTRACT_FILE} found. Run: extract first.")
        sys.exit(1)

    endpoint = url.rstrip("/")
    if not endpoint.endswith("/audio/transcriptions"):
        endpoint += "/audio/transcriptions"

    entries = [json.loads(l) for l in open(EXTRACT_FILE)]

    done = set()
    if RETRANSCRIBE_FILE.exists():
        with open(RETRANSCRIBE_FILE) as f:
            for line in f:
                done.add(json.loads(line)["hash"])

    pending = [e for e in entries if e["hash"] not in done]
    print(f"Endpoint: {endpoint}  (model={model}, concurrency={concurrency})")
    print(f"Total: {len(entries):,}  Done: {len(done):,}  Pending: {len(pending):,}")
    if not pending:
        print("Nothing to do.")
        return

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    session = requests.Session()
    write_lock = threading.Lock()
    counters = {"ok": 0, "errors": 0}

    out = open(RETRANSCRIBE_FILE, "a")
    bar = tqdm(total=len(pending), unit="clip", desc="Transcribing")

    def work(entry):
        last = None
        for attempt in range(retries):
            try:
                text, logprob, nospeech = _post_transcription(
                    session, endpoint, headers, model, prompt, entry["path"], timeout
                )
                record = {
                    "hash": entry["hash"],
                    "text": text,
                    "avg_logprob": logprob,
                    "no_speech_prob": nospeech,
                }
                with write_lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    counters["ok"] += 1
                    bar.update(1)
                return
            except Exception as e:
                last = e
                time.sleep(min(2**attempt, 10))

        with write_lock:
            counters["errors"] += 1
            bar.update(1)
            tqdm.write(f"ERROR {entry['hash']}: {last}")

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, pending))
    finally:
        bar.close()
        out.close()

    print(f"\nDone. OK: {counters['ok']:,}  Errors: {counters['errors']:,}")
    print(f"  -> {RETRANSCRIBE_FILE}")
    if counters["errors"]:
        print("  Re-run this command to retry the failed clips (it is resumable).")
    print("\nNext: build")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Build speakers.jsonl
# ─────────────────────────────────────────────────────────────────────────────


def normalize_text(text: str) -> str:
    """Light cleanup only — real transcript errors are fixed by re-transcribing."""
    text = text.replace("﻿", "").strip()
    text = re.sub(r"\s+", " ", text)

    # The dataset's opening clip is fully upper-cased, which makes espeak spell
    # letters out instead of reading words. Lower it while keeping a leading cap.
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 10 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        text = text.lower()
        text = text[:1].upper() + text[1:]

    return text.strip()


def cmd_build(
    use_original_text: bool,
    min_duration: float,
    max_duration: float,
    min_logprob: float,
    min_chars_per_sec: float,
):
    """Merge transcripts, apply filters, write speakers.jsonl."""
    if not EXTRACT_FILE.exists():
        print(f"No {EXTRACT_FILE} found. Run: extract first.")
        sys.exit(1)

    entries = [json.loads(l) for l in open(EXTRACT_FILE)]
    print(f"Input: {len(entries):,} extracted clips")

    retrans = {}
    if RETRANSCRIBE_FILE.exists() and not use_original_text:
        with open(RETRANSCRIBE_FILE) as f:
            for line in f:
                r = json.loads(line)
                retrans[r["hash"]] = r
        print(f"Using re-transcribed text for {len(retrans):,} clips")
    elif use_original_text:
        print("Using the dataset's shipped transcripts (--use-original-text)")
    else:
        print(f"WARNING: no {RETRANSCRIBE_FILE} — falling back to shipped transcripts.")
        print("         Those contain systematic errors. Run 'transcribe' first.")

    reasons = {
        "missing_wav": 0,
        "too_short": 0,
        "too_long": 0,
        "too_few_words": 0,
        "empty_text": 0,
        "low_confidence": 0,
        "text_too_sparse": 0,
    }
    kept = []

    for e in entries:
        if not Path(e["path"]).exists():
            reasons["missing_wav"] += 1
            continue

        dur = e.get("duration", 0.0)
        if dur < min_duration:
            reasons["too_short"] += 1
            continue
        if dur > max_duration:
            reasons["too_long"] += 1
            continue

        r = retrans.get(e["hash"])
        if r is not None:
            text = r["text"]
            if r.get("avg_logprob", 0.0) < min_logprob:
                reasons["low_confidence"] += 1
                continue
        else:
            text = e.get("text", "")

        text = normalize_text(text)
        if not text:
            reasons["empty_text"] += 1
            continue
        if len(text.split()) < MIN_WORDS:
            reasons["too_few_words"] += 1
            continue

        # A transcript far shorter than its audio means Whisper truncated or
        # dropped speech. Harmless for ASR, poison for TTS: the model would
        # learn to stretch these phonemes across the whole clip. Real speech
        # here sits near 13.5 chars/sec, so this only catches genuine misses.
        if dur > 0 and len(text) / dur < min_chars_per_sec:
            reasons["text_too_sparse"] += 1
            continue

        kept.append(
            {
                "hash": e["hash"],
                "path": e["path"],
                "text": text,
                "duration": dur,
                "speaker": e["speaker"],
            }
        )

    total_h = sum(e["duration"] for e in kept) / 3600
    print(f"\nKept: {len(kept):,}  ({total_h:.2f}h of audio)")
    dropped = {k: v for k, v in reasons.items() if v}
    if dropped:
        print("Dropped:")
        for reason, count in sorted(dropped.items(), key=lambda x: -x[1]):
            print(f"  {reason:<16}: {count:,}")

    if not kept:
        print("\nERROR: nothing survived filtering.")
        sys.exit(1)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPEAKERS_FILE, "w") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"\nWrote {SPEAKERS_FILE}")
    print("\nNext:")
    print("  uv run python scripts/prepare_dataset.py format")
    print("  (WAVs are already at 24kHz, so format skips ffmpeg and only runs G2P)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a HuggingFace TTS dataset into the kukuru-tts pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_extract = subparsers.add_parser(
        "extract", help="Download shards, decode, resample to 24kHz WAV"
    )
    p_extract.add_argument("--repo", default=HF_REPO, help="HuggingFace dataset repo")
    p_extract.add_argument(
        "--speaker", default=DEFAULT_SPEAKER, help="Speaker name (becomes the subdir)"
    )
    p_extract.add_argument(
        "--limit", type=int, default=None, help="Only extract N clips (smoke test)"
    )

    p_trans = subparsers.add_parser(
        "transcribe", help="Re-transcribe WAVs with faster-whisper (resumable)"
    )
    p_trans.add_argument("--model", default=WHISPER_MODEL, help="Whisper model size")
    p_trans.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "cpu"], help="Device"
    )
    p_trans.add_argument(
        "--compute-type", default="float16", help="float16 / int8_float16 / int8"
    )
    p_trans.add_argument(
        "--prompt", default=WHISPER_PROMPT, help="initial_prompt for proper nouns"
    )

    p_api = subparsers.add_parser(
        "transcribe-api",
        help="Re-transcribe via a remote OpenAI-compatible Whisper server",
    )
    p_api.add_argument(
        "--url",
        default=WHISPER_API_URL,
        help="Base URL, e.g. http://host:8000/v1 (env: KUKURU_WHISPER_URL)",
    )
    p_api.add_argument(
        "--model", default=WHISPER_API_MODEL, help="env: KUKURU_WHISPER_MODEL"
    )
    p_api.add_argument(
        "--api-key",
        default=WHISPER_API_KEY,
        help="Bearer token if the server needs one (env: KUKURU_WHISPER_KEY)",
    )
    p_api.add_argument(
        "--prompt", default=WHISPER_PROMPT, help="initial_prompt for proper nouns"
    )
    p_api.add_argument(
        "--concurrency", type=int, default=4, help="Parallel requests in flight"
    )
    p_api.add_argument(
        "--timeout", type=float, default=180.0, help="Per-request timeout (seconds)"
    )
    p_api.add_argument(
        "--retries", type=int, default=3, help="Attempts per clip before giving up"
    )

    p_build = subparsers.add_parser(
        "build", help="Filter and write dataset/speakers.jsonl"
    )
    p_build.add_argument(
        "--use-original-text",
        action="store_true",
        help="Keep the dataset's shipped transcripts instead of re-transcribed ones",
    )
    p_build.add_argument("--min-duration", type=float, default=MIN_DURATION_S)
    p_build.add_argument("--max-duration", type=float, default=MAX_DURATION_S)
    p_build.add_argument(
        "--min-chars-per-sec",
        type=float,
        default=6.0,
        help="Drop clips whose transcript is too short for their duration",
    )
    p_build.add_argument(
        "--min-logprob",
        type=float,
        default=-1.0,
        help="Drop re-transcribed clips below this Whisper avg_logprob",
    )

    args = parser.parse_args()

    if args.command == "extract":
        cmd_extract(args.speaker, args.limit, args.repo)
    elif args.command == "transcribe":
        cmd_transcribe(args.model, args.device, args.compute_type, args.prompt)
    elif args.command == "transcribe-api":
        cmd_transcribe_api(
            args.url,
            args.model,
            args.api_key,
            args.prompt,
            args.concurrency,
            args.timeout,
            args.retries,
        )
    elif args.command == "build":
        cmd_build(
            args.use_original_text,
            args.min_duration,
            args.max_duration,
            args.min_logprob,
            args.min_chars_per_sec,
        )


if __name__ == "__main__":
    main()
