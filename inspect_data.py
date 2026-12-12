"""Audit the SHL manifests, audio, cached transcripts, and actual model preprocessing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.signal import correlate, resample_poly
from transformers import AutoConfig

from train import (SAMPLE_RATE, Collate, Config, Record, WavDataset, atomic_json, load_processors,
                   make_split, read_audio, read_manifest, resolve_transcripts, transcript_repetition)


def summarize(values: list[float]) -> dict[str, float]:
    return {key: round(float(value), 6) for key, value in
            zip(("min", "median", "max"), np.quantile(values, [0, 0.5, 1]), strict=True)}


def probe_audio(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "format=format_name,duration:stream=codec_name,sample_rate,channels", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    metadata = json.loads(result.stdout)
    stream = metadata["streams"][0]
    return {"container": metadata["format"]["format_name"].split(",")[0],
            "codec": stream["codec_name"], "sample_rate": int(stream["sample_rate"]),
            "channels": stream["channels"], "duration_sec": float(metadata["format"]["duration"])}


def check_archive(path: Path, root: Path, files: list[Path]) -> dict:
    with zipfile.ZipFile(path) as archive:
        for file in files:
            member = archive.getinfo((Path("dataset") / file.relative_to(root)).as_posix())
            with file.open("rb") as stream:
                crc = 0
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if crc != member.CRC or file.stat().st_size != member.file_size:
                raise ValueError(f"Extracted file differs from source archive: {file}")
    return {"path": str(path), "matching_files": len(files)}


def manifest_columns(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return next(csv.reader(source))


def split_ids(records: list[Record], cfg: Config, path: Path | None) -> dict[str, str]:
    split = json.loads(path.read_text()) if path else make_split(records, cfg)
    cohorts = {}
    for name, key in (("train", "train"), ("validation", "val")):
        ids = split[f"{key}_ids"]
        indices = split[f"{key}_indices"]
        if ids != [records[i].sample_id for i in indices]:
            raise ValueError(f"Saved {name} IDs do not match current training manifest positions")
        for sample_id in ids:
            if sample_id in cohorts:
                raise ValueError(f"Duplicate or shared ID in train/validation split: {sample_id}")
            cohorts[sample_id] = name
    if len(cohorts) != len(records):
        raise ValueError("Audit split must cover the entire labeled manifest; use the full run split")
    return cohorts


def audio_overlap(first: Record, second: Record, cfg: Config) -> float:
    """Check a candidate pair for a shifted copy of a four-second waveform excerpt."""
    x, y = (resample_poly(read_audio(record.path, cfg), 1, 4).astype(np.float64)
            for record in (first, second))
    if len(x) > len(y):
        x, y = y, x
    length = min(SAMPLE_RATE, len(x))
    start = (len(x) - length) // 2
    ref = x[start:start + length].copy()
    ref -= ref.mean()
    sums = np.concatenate(([0.0], np.cumsum(y)))
    squares = np.concatenate(([0.0], np.cumsum(y * y)))
    energy = (squares[length:] - squares[:-length]) - (sums[length:] - sums[:-length]) ** 2 / length
    denom = np.sqrt(np.maximum(energy, 0)) * np.linalg.norm(ref)
    scores = np.divide(correlate(y, ref, mode="valid", method="fft"), denom,
                       out=np.zeros_like(denom), where=denom > 1e-12)
    return round(float(np.clip(np.max(np.abs(scores)), 0, 1)), 6)


def duplicate_checks(records: list[Record], rows: list[dict], cfg: Config) -> dict:
    digests = defaultdict(list)
    transcript_grams = []
    for record, row in zip(records, rows, strict=True):
        digests[row["decoded_sha256"]].append(row["key"])
        words = re.findall(r"\b[\w']+\b", record.transcript.casefold())
        transcript_grams.append(set(zip(*(words[i:] for i in range(5)))))

    candidates = []
    for i, j in combinations(range(len(rows)), 2):
        if rows[i]["cohort"] == rows[j]["cohort"]:
            continue
        first, second = records[i], records[j]
        first_stem = first.path.stem.split("_")[:2]
        second_stem = second.path.stem.split("_")[:2]
        similar_id = first_stem == second_stem
        grams_i, grams_j = transcript_grams[i], transcript_grams[j]
        shared = len(grams_i & grams_j) / max(1, len(grams_i | grams_j))
        if similar_id or shared >= 0.7:
            correlation = audio_overlap(first, second, cfg)
            candidates.append({"pair": [rows[i]["key"], rows[j]["key"]],
                               "shared_filename_stem": similar_id,
                               "transcript_fivegram_jaccard": round(shared, 6),
                               "audio_excerpt_abs_correlation": correlation})

    return {"exact_decoded_duplicates": [group for group in digests.values() if len(group) > 1],
            "cross_cohort_candidates": candidates,
            "candidate_pairs_above_0_95_audio_correlation":
                [item["pair"] for item in candidates if item["audio_excerpt_abs_correlation"] >= 0.95],
            "speaker_grouping": "Unavailable in supplied manifests"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional training config JSON")
    parser.add_argument("--split-json", type=Path, help="Saved split from the full training run")
    parser.add_argument("--archive", type=Path, help="Verify extracted files against this source zip")
    parser.add_argument("--out", type=Path, default=Path("runs/data_audit.json"))
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
    cfg = replace(cfg, auto_transcribe=False, local_files_only=True)
    cfg.validate()
    torch.set_num_threads(cfg.cpu_threads)

    root = Path(cfg.data_dir)
    train = read_manifest(cfg, "train", require_labels=True)
    test = read_manifest(cfg, "test")
    cohorts = split_ids(train, cfg, args.split_json)
    records = resolve_transcripts(train + test, cfg)
    raw_cfg = replace(cfg, asr_clean_punctuation_runs=False)
    raw = resolve_transcripts(train + test, raw_cfg)
    originals = resolve_transcripts(train + test, replace(raw_cfg, asr_retry_repetitions=False))
    extractor, tokenizer = load_processors(cfg)
    encoder = AutoConfig.from_pretrained(cfg.audio_encoder, revision=cfg.audio_revision, local_files_only=True)
    dataset = WavDataset(records, cfg, extractor, tokenizer, training=False)
    rows = []
    batch_checks = {}
    first_items = {}

    for index, (record, raw_record, original) in enumerate(zip(records, raw, originals, strict=True)):
        source = probe_audio(record.path)
        audio = read_audio(record.path, cfg)
        frame_length = len(audio)
        for kernel, stride in zip(encoder.conv_kernel, encoder.conv_stride, strict=True):
            frame_length = (frame_length - kernel) // stride + 1
        repetition, words = transcript_repetition(record.transcript)
        original_repetition, _ = transcript_repetition(original.transcript)
        raw_tokens = len(tokenizer(record.transcript, truncation=False, verbose=False)["input_ids"])
        before_cleanup_tokens = len(tokenizer(raw_record.transcript, truncation=False, verbose=False)["input_ids"])
        prepared = dataset[index]
        waveform, tokens = prepared["waveform"], prepared["tokens"]
        if (frame_length < 1 or waveform.shape != audio.shape or waveform.dtype != torch.float32
                or not waveform.isfinite().all() or len(tokens) != min(raw_tokens, cfg.max_text_tokens)
                or prepared["label"] != record.label or prepared["id"] != record.sample_id):
            raise ValueError(f"Invalid model input for {record.split}/{record.sample_id}")
        cohort = cohorts[record.sample_id] if record.split == "train" else "test"
        if cohort not in batch_checks:
            if cohort not in first_items:
                first_items[cohort] = prepared
            elif (len(first_items[cohort]["waveform"]) != len(waveform)
                  and len(first_items[cohort]["tokens"]) != len(tokens)):
                batch = Collate(tokenizer.pad_token_id)([first_items.pop(cohort), prepared])
                for stream in ("audio", "text"):
                    torch.testing.assert_close(batch[f"{stream}_valid"].sum(1), batch[f"{stream}_lengths"])
                batch_checks[cohort] = {"audio_lengths": batch["audio_lengths"].tolist(),
                                        "token_lengths": batch["text_lengths"].tolist()}
        rows.append({"key": f"{record.split}/{record.sample_id}", "cohort": cohort, "label": record.label,
                     **source, "decoded_samples": len(audio), "wav2vec_frames": frame_length,
                     "decoded_sha256": hashlib.sha256(np.asarray(audio, dtype="<f4").tobytes()).hexdigest(),
                     "decoded_rms": round(float(np.sqrt(np.mean(audio ** 2))), 6),
                     "near_full_scale_fraction": round(float(np.mean(np.abs(audio) >= 0.99)), 6),
                     "normalized_mean": round(float(waveform.mean()), 6),
                     "normalized_std": round(float(waveform.std(unbiased=False)), 6),
                     "asr_words": words, "bert_tokens_before_punctuation_cleanup": before_cleanup_tokens,
                     "bert_tokens_before_truncation": raw_tokens, "bert_tokens": len(tokens),
                     "original_asr_repetition": round(original_repetition, 6),
                     "asr_repetition": round(repetition, 6),
                     "asr_retry_selected": raw_record.transcript != original.transcript,
                     "asr_punctuation_cleaned": record.transcript != raw_record.transcript,
                     "asr_empty_placeholder": record.transcript == "[No speech detected]"})

    paths = [record.path for record in records]
    manifest_audio = set(paths)
    manifest_paths = [root / cfg.train_manifest, root / cfg.test_manifest]
    unlisted = sorted(str(p) for p in (root / "audios").rglob("*.wav") if p not in manifest_audio)
    archive = check_archive(args.archive, root, paths + manifest_paths) if args.archive else None
    report = {"manifest_columns": {p.name: manifest_columns(p) for p in manifest_paths},
              "source_archive": archive, "unlisted_wav_files": unlisted,
              "preprocessing": {"sample_rate": SAMPLE_RATE, "max_audio_sec": cfg.max_audio_sec,
                                "max_text_tokens": cfg.max_text_tokens,
                                "waveform_processor_normalization": extractor.do_normalize,
                                "augmentation_enabled_during_audit": False},
              "cohorts": {}, "mixed_length_batch_checks": batch_checks,
              "duplicate_checks": duplicate_checks(records, rows, cfg), "clips": rows}
    for cohort in ("train", "validation", "test"):
        group = [row for row in rows if row["cohort"] == cohort]
        labels = sorted(row["label"] for row in group if row["label"] is not None)
        report["cohorts"][cohort] = {
            "count": len(group), "label_counts": dict(Counter(labels)),
            "containers": dict(Counter(row["container"] for row in group)),
            "source_rates": dict(Counter(row["sample_rate"] for row in group)),
            "source_channels": dict(Counter(row["channels"] for row in group)),
            "duration_sec": summarize([row["duration_sec"] for row in group]),
            "source_clips_over_cap": sum(row["duration_sec"] > cfg.max_audio_sec for row in group),
            "model_audio_sec": summarize([row["decoded_samples"] / SAMPLE_RATE for row in group]),
            "decoded_rms": summarize([row["decoded_rms"] for row in group]),
            "bert_tokens_before_truncation": summarize([row["bert_tokens_before_truncation"] for row in group]),
            "token_truncations": sum(row["bert_tokens_before_truncation"] > cfg.max_text_tokens for row in group),
            "asr_retries_selected": sum(row["asr_retry_selected"] for row in group),
            "asr_punctuation_cleanups": sum(row["asr_punctuation_cleaned"] for row in group),
            "asr_empty_placeholders": sum(row["asr_empty_placeholder"] for row in group),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    print(f"DATA_AUDIT verified {len(rows)} model inputs and wrote {args.out}")
    for cohort, summary in report["cohorts"].items():
        print(f"{cohort.upper()} n={summary['count']} labels={summary['label_counts']} "
              f"median_seconds={summary['duration_sec']['median']:.2f} "
              f"over_audio_cap={summary['source_clips_over_cap']} "
              f"token_truncations={summary['token_truncations']} asr_retries={summary['asr_retries_selected']} "
              f"punctuation_cleanups={summary['asr_punctuation_cleanups']}")


if __name__ == "__main__":
    main()
