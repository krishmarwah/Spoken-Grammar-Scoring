"""Train the SHL spoken grammar scorer on CPU."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
import wave
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16_000
MIN_SCORE, MAX_SCORE = 1.0, 5.0
ASR_PUNCTUATION_RUN = re.compile(r"(?P<mark>[.!?,*])(?:[ \t]*(?P=mark)){4,}")


# 1. Configuration and CLI

@dataclass
class Config:
    data_dir: str = "dataset"  # Use the extracted SHL folder.
    train_manifest: str = "csvs/train.csv"  # SHL labels live in this manifest.
    test_manifest: str = "csvs/test.csv"  # SHL evaluation IDs live in this manifest.
    transcript_csv: str = "csvs/transcripts.csv"  # Reuse transcripts for a given audio window.
    ffmpeg: str = "ffmpeg"  # System decoder for AAC/MP4 clips labeled .wav.
    audio_encoder: str = "facebook/wav2vec2-base"  # Keep the required wav2vec 2.0 family at base size.
    text_encoder: str = "google/bert_uncased_L-4_H-256_A-4"  # Small BERT lowers CPU cost.
    audio_revision: str = "main"  # Resolve pretrained weights to a commit when loaded.
    text_revision: str = "main"  # Resolve pretrained weights to a commit when loaded.
    asr_encoder: str = "openai/whisper-base.en"  # English ASR for the missing transcripts.
    asr_revision: str = "main"  # Keep the ASR model revision configurable.
    asr_retry_repetitions: bool = True  # Retry obvious Whisper repetition loops on overlapping short windows.
    asr_clean_punctuation_runs: bool = True  # Collapse ASR punctuation loops before BERT tokenization.
    auto_transcribe: bool = True  # Fill missing transcripts locally before training.
    local_files_only: bool = False  # Allow downloads on the first run.
    output_dir: str = "runs/default"  # Keep training outputs together.
    checkpoint_name: str = "last.pt"  # Save the final epoch even when validation worsens.
    best_checkpoint_name: str = "best.pt"  # Keep validation selection separate from the final epoch.
    test_predictions_name: str = "Predictions.csv"  # Put test scores alongside each run's checkpoint.
    save_best: bool = True  # Retain the checkpoint with lowest validation RMSE.
    seed: int = 42  # Fix split, initialization, shuffle, and augmentation.
    device: str = "cpu"  # CPU is the assignment's expected runtime.
    cpu_threads: int = 4  # Avoid oversubscribing a laptop CPU.
    d_model: int = 128  # Limit new parameter count on 68 labeled clips.
    n_heads: int = 4  # The assessor requires four audio Transformer heads.
    dropout: float = 0.1  # Modestly regularize the newly trained layers.
    transformer_ffn_dim: int = 256  # Keep the audio Transformer feed-forward block compact.
    gru_hidden_size: int = 64  # Two directions concatenate to d_model at the default width.
    gru_layers: int = 1  # A single recurrent layer limits overhead on the small split.
    head_hidden_size: int = 64  # Keep the scalar MLP compact.
    score_bound: str = "sigmoid"  # Smooth scaling gives a useful slope near score 3.
    max_audio_sec: float = 60.0  # Give the model the full rubric window when CPU time permits.
    max_text_tokens: int = 256  # Cover typical responses while bounding BERT cost.
    batch_size: int = 2  # Keep CPU memory use modest for long clips.
    epochs: int = 3  # Fit a few epochs into the live session.
    num_workers: int = 2  # Exercise the required multi-worker augmentation path.
    grad_accum_steps: int = 1  # Use one optimizer update per batch by default.
    lr_seq: float = 3e-4  # Newly initialized sequence layers need movement in few steps.
    lr_head: float = 1e-3  # Let the layer mixes, gate, and scalar head adapt faster.
    weight_decay: float = 0.01  # The assessor specifies this value for decay groups.
    warmup_ratio: float = 0.1  # Avoid the largest LR on the first update.
    grad_clip: float = 1.0  # Limit large global updates through recurrent and attention blocks.
    l1_weight: float = 0.5  # Equal weighted terms at a one-point error.
    mse_weight: float = 0.5  # Penalize larger misses more strongly.
    augment: bool = True  # Waveform augmentation is required for the main training run.
    gain_db: float = 6.0  # PDF gain bound in both directions.
    snr_range: tuple[float, float] = (15.0, 30.0)  # PDF Gaussian noise range.
    val_split: float = 0.2  # Hold out roughly 14 of the 68 labeled clips.
    cache_features: bool = False  # Enable if repeated clean validation forwards justify RAM use.
    max_samples: int = 0  # Zero uses all labeled rows.

    def validate(self) -> None:
        predictions = Path(self.test_predictions_name)
        if (predictions.name != self.test_predictions_name or predictions.suffix.lower() != ".csv"
                or predictions.name in {self.checkpoint_name, self.best_checkpoint_name}):
            raise ValueError("test_predictions_name must be a CSV filename distinct from the checkpoints")
        positives = ("cpu_threads", "d_model", "gru_hidden_size", "gru_layers",
                     "transformer_ffn_dim", "head_hidden_size", "max_audio_sec",
                     "batch_size", "epochs", "grad_accum_steps", "lr_seq", "lr_head")
        for name in positives:
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.n_heads != 4 or self.d_model % self.n_heads:
            raise ValueError("n_heads must be 4 and d_model must be divisible by 4")
        if self.weight_decay != 0.01:
            raise ValueError("The assignment requires weight_decay=0.01")
        if self.max_text_tokens < 2 or self.num_workers < 0 or self.seed < 0:
            raise ValueError("Require max_text_tokens >= 2 and nonnegative workers and seed")
        if self.max_samples < 0 or self.max_samples == 1:
            raise ValueError("max_samples must be zero or at least two")
        if not 0 < self.val_split < 1 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("val_split must be in (0,1) and warmup_ratio in [0,1)")
        if not 0 <= self.dropout < 1 or not math.isfinite(self.grad_clip) or self.grad_clip < 0:
            raise ValueError("Require dropout in [0,1) and finite grad_clip >= 0")
        weights = (self.l1_weight, self.mse_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) == 0:
            raise ValueError("Provide finite nonnegative loss weights with at least one positive")
        if (len(self.snr_range) != 2 or any(not math.isfinite(x) for x in self.snr_range)
                or self.snr_range[0] > self.snr_range[1]
                or not math.isfinite(self.gain_db) or self.gain_db < 0):
            raise ValueError("Require ordered finite SNR bounds and finite gain_db >= 0")
        if self.score_bound not in {"sigmoid", "tanh"}:
            raise ValueError("score_bound must be sigmoid or tanh")


PRESETS = {
    "default": {},
    "cpu_fast": {"max_audio_sec": 30.0, "output_dir": "runs/cpu_fast"},
    "smoke": {
        "max_samples": 8, "max_audio_sec": 4.0, "epochs": 1, "cache_features": True,
        "asr_encoder": "openai/whisper-tiny.en", "output_dir": "runs/smoke",
    },
}


def parse_config(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON config path or a named preset")
    parser.add_argument("--smoke", action="store_true", help="Use the short CPU smoke preset")
    for field in fields(Config):
        default = field.default
        options = {"default": argparse.SUPPRESS}
        if isinstance(default, bool):
            options["action"] = argparse.BooleanOptionalAction
        elif isinstance(default, tuple):
            options.update(type=type(default[0]), nargs=len(default))
        else:
            options["type"] = type(default)
        parser.add_argument(f"--{field.name}", **options)
    args = vars(parser.parse_args(argv))
    config_source = args.pop("config")
    smoke = args.pop("smoke")
    base = dict(PRESETS["smoke"]) if smoke else {}
    if config_source:
        overrides = (PRESETS[config_source] if config_source in PRESETS
                     else json.loads(Path(config_source).read_text()))
        if not isinstance(overrides, dict):
            parser.error("--config must describe a JSON object")
        base.update(overrides)
    model_fields = {field.name for field in fields(Config)}
    if unknown := base.keys() - model_fields:
        parser.error(f"unknown config fields: {sorted(unknown)}")
    base.update(args)
    try:
        cfg = Config(**base)
        for field in fields(Config):
            actual = getattr(cfg, field.name)
            expected = type(field.default)
            if expected is tuple:
                if not isinstance(actual, (list, tuple)):
                    raise ValueError(f"{field.name} must be a list or tuple")
                setattr(cfg, field.name, tuple(actual))
            elif expected is float and type(actual) in (float, int):
                setattr(cfg, field.name, float(actual))
            elif type(actual) is not expected:
                raise ValueError(f"{field.name} must be {expected.__name__}")
        cfg.validate()
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    return cfg


# 2. Reproducibility

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader sets separate initial seeds before calling this function."""
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def seeded_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# 3. Data, preprocessing, augmentation and collation

@dataclass(frozen=True)
class Record:
    sample_id: str
    split: str
    path: Path
    label: float | None
    transcript: str = ""


def read_manifest(cfg: Config, split: str, *, require_labels: bool = False) -> list[Record]:
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown manifest split: {split}")
    root = Path(cfg.data_dir)
    path = root / (cfg.train_manifest if split == "train" else cfg.test_manifest)
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if "filename" not in (reader.fieldnames or []):
            raise ValueError(f"{path} must contain a filename column")
        if require_labels and "label" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a label column")
        records = []
        seen = set()
        seen_files = set()
        for row in reader:
            sample_id = (row["filename"] or "").strip()
            if sample_id in {"", ".", ".."} or Path(sample_id).name != sample_id or sample_id in seen:
                raise ValueError(f"{path}:{reader.line_num} has an invalid or duplicate filename: {sample_id!r}")
            seen.add(sample_id)
            audio_name = sample_id if sample_id.lower().endswith(".wav") else f"{sample_id}.wav"
            audio_path = root / "audios" / split / audio_name
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            resolved = audio_path.resolve()
            if resolved in seen_files:
                raise ValueError(f"{path}:{reader.line_num} references audio already listed: {audio_path}")
            seen_files.add(resolved)
            label_text = (row.get("label") or "").strip()
            label = float(label_text) if label_text else None
            if (label is None and require_labels) or (label is not None and not MIN_SCORE <= label <= MAX_SCORE):
                raise ValueError(f"{path}:{reader.line_num} has an invalid label: {label_text!r}")
            records.append(Record(sample_id, split, audio_path, label, (row.get("transcript") or "").strip()))
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    if len({record.label is None for record in records}) != 1:
        raise ValueError(f"{path} mixes labeled and unlabeled rows")
    return records


def make_split(records: list[Record], cfg: Config) -> dict:
    """Stratify exact scores when feasible, otherwise use coarse bands."""
    rng = random.Random(cfg.seed)
    indices = list(range(len(records)))
    if cfg.max_samples:
        indices = sorted(rng.sample(indices, min(cfg.max_samples, len(indices))))
    if len(indices) < 2:
        raise ValueError("At least two labeled rows are needed for a train/validation split")
    n_val = min(len(indices) - 1, max(1, round(len(indices) * cfg.val_split)))
    scores = {i: records[i].label for i in indices}
    if any(score is None for score in scores.values()):
        raise ValueError("Train/validation split requires labels")
    coarse = {i: (0 if s <= 2.5 else 1 if s <= 3.5 else 2) for i, s in scores.items()}
    val = None
    strategy = "seeded unstratified"
    for name, labels in (("exact scores", scores), ("coarse score bands", coarse)):
        groups = defaultdict(list)
        for i in indices:
            groups[labels[i]].append(i)
        if len(groups) > n_val or len(groups) > len(indices) - n_val or min(map(len, groups.values())) < 2:
            continue
        ideal = {label: n_val * len(group) / len(indices) for label, group in groups.items()}
        allocations = {label: 1 for label in groups}
        for _ in range(n_val - len(groups)):
            available = [label for label, group in groups.items() if allocations[label] < len(group) - 1]
            label = max(available, key=lambda key: (ideal[key] - allocations[key], key))
            allocations[label] += 1
        val = {i for label, group in groups.items() for i in rng.sample(group, allocations[label])}
        strategy = name
        break
    if val is None:
        val = set(rng.sample(indices, n_val))
    train, validation = [i for i in indices if i not in val], sorted(val)
    return {"train_indices": train, "val_indices": validation, "strategy": strategy,
            "train_ids": [records[i].sample_id for i in train],
            "val_ids": [records[i].sample_id for i in validation]}


def read_audio(path: Path, cfg: Config) -> np.ndarray:
    """Decode first seconds as mono float32 at 16 kHz, using FFmpeg for AAC/MP4."""
    from scipy.signal import resample_poly

    cap = round(cfg.max_audio_sec * SAMPLE_RATE)
    try:
        with wave.open(str(path), "rb") as source:
            rate, channels = source.getframerate(), source.getnchannels()
            width = source.getsampwidth()
            if width != 2:
                raise wave.Error("The PCM fast path expects 16-bit audio")
            raw = source.readframes(math.ceil(cfg.max_audio_sec * rate))
        pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
        samples = pcm.astype(np.float32).mean(axis=1) / 32768.0
        if rate != SAMPLE_RATE and samples.size:
            divisor = math.gcd(rate, SAMPLE_RATE)
            samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    except (wave.Error, EOFError):
        decoder = shutil.which(cfg.ffmpeg)
        if decoder is None:
            raise RuntimeError(f"{path} needs FFmpeg. Install it or set --ffmpeg to its executable.") from None
        result = subprocess.run(
            [decoder, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
             "-t", str(cfg.max_audio_sec), "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-f", "f32le", "pipe:1"],
            capture_output=True, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"FFmpeg failed for {path}: {result.stderr.decode(errors='replace').strip()}")
        samples = np.frombuffer(result.stdout, dtype="<f4")
    samples = np.asarray(samples[:cap], dtype=np.float32).copy()
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Empty or nonfinite decoded waveform: {path}")
    if not samples.any():
        raise ValueError(f"Decoded audio is entirely silent: {path}")
    return samples


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def transcript_repetition(text: str) -> tuple[float, int]:
    """Return the repeated four-gram fraction and word count of a transcript."""
    words = re.findall(r"\b[\w']+\b", text.casefold())
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    return (1 - len(set(grams)) / len(grams) if grams else 0.0), len(words)


def resolve_transcripts(records: list[Record], cfg: Config) -> list[Record]:
    """Load transcript sidecar or run local Whisper on missing clean audio windows."""
    path = Path(cfg.data_dir) / cfg.transcript_csv
    cap = round(cfg.max_audio_sec * SAMPLE_RATE)
    entries = {}
    required = ["split", "sample_id", "max_audio_samples", "transcript"]
    provenance = ["asr_encoder", "asr_revision", "asr_decoding"]
    columns = required + provenance
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not set(required).issubset(reader.fieldnames or []):
                raise ValueError(f"{path} must contain {required}")
            for row in reader:
                key = (row["split"], row["sample_id"], int(row["max_audio_samples"]),
                       row.get("asr_encoder") or "", row.get("asr_revision") or "",
                       row.get("asr_decoding") or "")
                if key in entries or not (row["transcript"] or "").strip():
                    raise ValueError(f"{path} has a duplicate key or blank transcript: {key}")
                entries[key] = row["transcript"].strip()

    def cache_key(record: Record, decoding: str = "") -> tuple[str, str, int, str, str, str]:
        return record.split, record.sample_id, cap, cfg.asr_encoder, cfg.asr_revision, decoding

    def manual_text(record: Record) -> str:
        return record.transcript or entries.get((record.split, record.sample_id, cap, "", "", ""), "")

    def lookup(record: Record) -> str:
        retried = entries.get(cache_key(record, "overlap_retry"), "") if cfg.asr_retry_repetitions else ""
        return manual_text(record) or retried or entries.get(cache_key(record), "")

    pending = [record for record in records if not lookup(record)]
    if pending and not cfg.auto_transcribe:
        raise ValueError(f"{len(pending)} missing transcripts for this cutoff in {path}; enable --auto_transcribe")

    def needs_retry(record: Record) -> bool:
        if manual_text(record) or cache_key(record, "overlap_retry") in entries:
            return False
        fraction, count = transcript_repetition(entries.get(cache_key(record), ""))
        return count >= 24 and fraction > 0.4

    retry_enabled = cfg.asr_retry_repetitions and cfg.auto_transcribe
    if pending or (retry_enabled and any(needs_retry(record) for record in records)):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        from tqdm import tqdm

        if pending:
            print(f"Transcribing {len(pending)} clean window(s) with {cfg.asr_encoder} on CPU", flush=True)
        options = {"revision": cfg.asr_revision, "local_files_only": cfg.local_files_only}
        processor = AutoProcessor.from_pretrained(cfg.asr_encoder, **options)
        encoder = AutoModelForSpeechSeq2Seq.from_pretrained(cfg.asr_encoder, **options).eval()
        transcribe = pipeline("automatic-speech-recognition", model=encoder, tokenizer=processor.tokenizer,
                              feature_extractor=processor.feature_extractor, device=-1)
        empty_ids = []
        for record in tqdm(pending, desc="ASR", unit="clip"):
            audio = read_audio(record.path, cfg)
            with torch.no_grad():
                options = {"return_timestamps": True} if len(audio) > 30 * SAMPLE_RATE else {}
                result = transcribe(audio, **options)
            transcript = result["text"].strip()
            if not transcript:
                empty_ids.append(f"{record.split}/{record.sample_id}")
            entries[cache_key(record)] = transcript or "[No speech detected]"
        if empty_ids:
            print(f"ASR_EMPTY count={len(empty_ids)} ids={','.join(empty_ids)}", flush=True)

        # Preserve the original text for old checkpoints and for comparison.
        # Retry just the suspicious outputs and keep the retry only if it is usable.
        retry_records = [record for record in records if needs_retry(record)] if retry_enabled else []
        repaired_ids = []
        for record in tqdm(retry_records, desc="ASR repetition retry", unit="clip", disable=not retry_records):
            audio = read_audio(record.path, cfg)
            with torch.no_grad():
                candidate = transcribe(audio, chunk_length_s=20, stride_length_s=4)["text"].strip()
            fraction, count = transcript_repetition(candidate)
            original = entries[cache_key(record)]
            if count >= 20 and fraction <= 0.4:
                repaired_ids.append(f"{record.split}/{record.sample_id}")
            else:
                candidate = original
            entries[cache_key(record, "overlap_retry")] = candidate
        if retry_records:
            print(f"ASR_REPETITION retried={len(retry_records)} repaired={len(repaired_ids)} "
                  f"ids={','.join(repaired_ids)}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(columns)
            writer.writerows((*key[:3], value, *key[3:]) for key, value in entries.items())
        os.replace(temp, path)
    resolved = []
    for record in records:
        transcript = lookup(record)
        if cfg.asr_clean_punctuation_runs and not manual_text(record):
            transcript = ASR_PUNCTUATION_RUN.sub(r"\g<mark>", transcript)
        resolved.append(replace(record, transcript=transcript))
    return resolved


def apply_gain(waveform: np.ndarray, db: float) -> np.ndarray:
    return waveform * (10.0 ** (db / 20.0))


def add_gaussian_noise(waveform: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(np.square(waveform, dtype=np.float64))
    if power == 0:
        return waveform.copy()
    noise = rng.standard_normal(len(waveform), dtype=np.float32)
    noise_power = np.mean(np.square(noise, dtype=np.float64))
    if noise_power == 0:
        raise ValueError("Gaussian draw has zero power")
    return waveform + noise * math.sqrt(power / (noise_power * 10.0 ** (snr_db / 10.0)))


def augment_audio(waveform: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    gain = rng.uniform(-cfg.gain_db, cfg.gain_db)
    snr = rng.uniform(*cfg.snr_range)
    return add_gaussian_noise(apply_gain(waveform, gain), snr, rng)


class WavDataset(Dataset):
    """Decode, cap, augment, then process a waveform and clean transcript on demand."""

    def __init__(self, records: list[Record], cfg: Config, extractor, tokenizer, *, training: bool):
        if not records or any(not record.transcript for record in records):
            raise ValueError("WavDataset requires nonempty records with transcripts")
        self.records, self.cfg, self.training = records, cfg, training
        self.extractor, self.tokenizer = extractor, tokenizer
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        waveform = read_audio(record.path, self.cfg)
        if self.training and self.cfg.augment:
            # SeedSequence separates samples and epochs even if worker assignment changes.
            rng = np.random.default_rng(np.random.SeedSequence((self.cfg.seed, self.epoch, index)))
            waveform = augment_audio(waveform, self.cfg, rng)
        values = self.extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values[0]
        tokens = self.tokenizer(record.transcript, truncation=True, max_length=self.cfg.max_text_tokens)
        return {"id": record.sample_id, "waveform": values, "tokens": torch.tensor(tokens["input_ids"]),
                "label": record.label}


def valid_mask(lengths: Tensor, size: int) -> Tensor:
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


@dataclass(frozen=True)
class Collate:
    pad_token_id: int

    def __call__(self, items: list[dict]) -> dict:
        if not items:
            raise ValueError("Cannot collate an empty batch")
        audio_lengths = torch.tensor([x["waveform"].numel() for x in items])
        text_lengths = torch.tensor([x["tokens"].numel() for x in items])
        if (audio_lengths <= 0).any() or (text_lengths <= 0).any():
            raise ValueError("Every sample needs audio and at least one token")
        waveform = pad_sequence([x["waveform"] for x in items], batch_first=True)
        tokens = pad_sequence([x["tokens"] for x in items], batch_first=True, padding_value=self.pad_token_id)
        labels = [x["label"] for x in items]
        if any(x is None for x in labels) and not all(x is None for x in labels):
            raise ValueError("A batch cannot mix labeled and unlabeled examples")
        return {"ids": [x["id"] for x in items], "waveform": waveform,
                "audio_lengths": audio_lengths, "audio_valid": valid_mask(audio_lengths, waveform.size(1)),
                "tokens": tokens, "text_lengths": text_lengths, "text_valid": valid_mask(text_lengths, tokens.size(1)),
                "labels": None if labels[0] is None else torch.tensor(labels, dtype=torch.float32)}


def make_loader(dataset: WavDataset, cfg: Config, *, shuffle: bool) -> DataLoader:
    if dataset.tokenizer.pad_token_id is None:
        raise ValueError("BERT tokenizer must provide a pad token")
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers,
                      collate_fn=Collate(dataset.tokenizer.pad_token_id), worker_init_fn=seed_worker,
                      generator=seeded_generator(cfg.seed + (1 if shuffle else 2)))


def processor_options(cfg: Config, revision: str) -> dict:
    return {"revision": revision, "local_files_only": cfg.local_files_only}


def load_processors(cfg: Config):
    from transformers import AutoFeatureExtractor, AutoTokenizer

    extractor = AutoFeatureExtractor.from_pretrained(cfg.audio_encoder, **processor_options(cfg, cfg.audio_revision))
    if extractor.sampling_rate != SAMPLE_RATE:
        raise ValueError("The selected audio encoder must accept 16 kHz audio")
    tokenizer = AutoTokenizer.from_pretrained(cfg.text_encoder, **processor_options(cfg, cfg.text_revision))
    if cfg.max_text_tokens > tokenizer.model_max_length:
        raise ValueError("max_text_tokens exceeds the tokenizer capacity")
    return extractor, tokenizer


# 4. Model components

class LayerWeightedSum(nn.Module):
    """Mix L hidden tensors shaped (B, T, H) with a single layer-axis softmax."""

    def __init__(self, layers: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(layers))

    def forward(self, states: tuple[Tensor, ...]) -> Tensor:
        if len(states) != self.logits.numel() or len({state.shape for state in states}) != 1:
            raise ValueError("Hidden states must match the configured layer count and shape")
        weights = self.logits.softmax(dim=0)
        mixed = weights[0] * states[0]
        for index, state in enumerate(states[1:], start=1):
            mixed = mixed + weights[index] * state
        return mixed


def check_mask(sequence: Tensor, valid: Tensor) -> None:
    if (sequence.ndim != 3 or sequence.shape[:2] != valid.shape or valid.dtype != torch.bool
            or not valid.any(dim=1).all()):
        raise ValueError("Expected a (B,T,D) sequence with a nonempty (B,T) bool valid mask per row")


def masked_mean(sequence: Tensor, valid: Tensor) -> Tensor:
    check_mask(sequence, valid)
    return sequence.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / valid.sum(1, keepdim=True)


def pad_hidden_rows(rows: list[tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    return tuple(pad_sequence(layer, batch_first=True) for layer in zip(*rows, strict=True))


class AudioStream(nn.Module):
    """Map (B, samples) to (B, frames, d) and (B, d). Frame mask True means valid."""

    def __init__(self, encoder: nn.Module, cfg: Config, use_sample_mask: bool):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.use_sample_mask = use_sample_mask
        spec = encoder.config
        # The first item is the Transformer input embedding, followed by all block outputs.
        self.mix = LayerWeightedSum(spec.num_hidden_layers + 1)
        self.projection = nn.Linear(spec.hidden_size, cfg.d_model)
        self.transformer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, dim_feedforward=cfg.transformer_ffn_dim, dropout=cfg.dropout, batch_first=True,
        )
        self.pool_score = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)

    @torch.no_grad()
    def encode(self, waveform: Tensor, lengths: Tensor) -> tuple[tuple[Tensor, ...], Tensor]:
        if waveform.ndim != 2 or lengths.shape != (waveform.size(0),):
            raise ValueError("Expected waveforms (B,S) and lengths (B,)")
        if (lengths <= 0).any() or (lengths > waveform.size(1)).any():
            raise ValueError("Audio lengths must be positive and at most the padded sample count")
        frame_lengths = self.encoder._get_feat_extract_output_lengths(lengths, add_adapter=False)
        if (frame_lengths <= 0).any():
            raise ValueError("A waveform is too short for the wav2vec convolution stack")
        rows = []
        # Base uses GroupNorm and expects no input mask. Per-clip forwards prevent
        # padded zeros from affecting the frozen frontend or its self-attention.
        for sample, length, expected in zip(waveform, lengths.tolist(), frame_lengths.tolist(), strict=True):
            values = sample[:length].unsqueeze(0)
            kwargs = {"attention_mask": torch.ones_like(values, dtype=torch.long)} if self.use_sample_mask else {}
            states = self.encoder(values, output_hidden_states=True, **kwargs).hidden_states
            if states[0].size(1) != expected:
                raise ValueError(f"Expected {expected} wav2vec frames, got {states[0].size(1)}")
            rows.append(tuple(state.squeeze(0) for state in states))
        hidden = pad_hidden_rows(rows)
        return hidden, valid_mask(frame_lengths, hidden[0].size(1))

    def forward(self, states: tuple[Tensor, ...], valid: Tensor) -> tuple[Tensor, Tensor]:
        sequence = self.projection(self.mix(states))
        check_mask(sequence, valid)
        sequence = self.transformer(sequence, src_key_padding_mask=~valid)
        logits = self.pool_score(sequence).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * sequence.masked_fill(~valid.unsqueeze(-1), 0)).sum(dim=1)
        return sequence, pooled


class TextStream(nn.Module):
    """Map token IDs (B,T) to (B,T,d) and (B,d). Token mask True means valid."""

    def __init__(self, encoder: nn.Module, cfg: Config):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        spec = encoder.config
        self.mix = LayerWeightedSum(spec.num_hidden_layers + 1)
        self.projection = nn.Linear(spec.hidden_size, cfg.d_model)
        self.gru = nn.GRU(cfg.d_model, cfg.gru_hidden_size, cfg.gru_layers, batch_first=True,
                          bidirectional=True, dropout=cfg.dropout if cfg.gru_layers > 1 else 0.0)
        width = 2 * cfg.gru_hidden_size
        self.token_projection = nn.Identity() if width == cfg.d_model else nn.Linear(width, cfg.d_model)
        self.pool_projection = nn.Linear(2 * width, cfg.d_model)

    @torch.no_grad()
    def encode(self, tokens: Tensor, valid: Tensor) -> tuple[Tensor, ...]:
        check_mask(tokens.unsqueeze(-1), valid)
        return self.encoder(input_ids=tokens, attention_mask=valid.long(),
                            output_hidden_states=True).hidden_states

    def forward(self, states: tuple[Tensor, ...], valid: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        projected = self.projection(self.mix(states))
        check_mask(projected, valid)
        if lengths.shape != (valid.size(0),) or not torch.equal(valid_mask(lengths, valid.size(1)), valid):
            raise ValueError("Packed GRU needs contiguous right padding and matching lengths")
        packed = pack_padded_sequence(projected, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.gru(packed)
        sequence, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=valid.size(1))
        mean = masked_mean(sequence, valid)
        maximum = sequence.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=1)
        pooled = self.pool_projection(torch.cat((mean, maximum), dim=-1))
        return self.token_projection(sequence), pooled


class CrossModalAttention(nn.Module):
    """Use text (B,T,d) to query audio (B,F,d). Both masks use True for valid positions."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.attention = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, text: Tensor, audio: Tensor, text_valid: Tensor, audio_valid: Tensor) -> Tensor:
        check_mask(text, text_valid)
        check_mask(audio, audio_valid)
        attended, _ = self.attention(text, audio, audio, key_padding_mask=~audio_valid, need_weights=False)
        return masked_mean(self.norm(text + attended), text_valid)


class GatedFusion(nn.Module):
    """Combine three (B,d) sources using weights (B,3,d) across the source axis."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.gate = nn.Linear(3 * width, 3 * width)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def weights(self, a: Tensor, t: Tensor, c: Tensor) -> Tensor:
        if a.ndim != 2 or a.shape != t.shape or a.shape != c.shape or a.size(1) != self.width:
            raise ValueError(f"Fusion requires three vectors shaped (B,{self.width})")
        logits = self.gate(torch.cat((a, t, c), dim=-1))
        return logits.reshape(a.size(0), 3, self.width).softmax(dim=1)

    def forward(self, a: Tensor, t: Tensor, c: Tensor) -> Tensor:
        return (self.weights(a, t, c) * torch.stack((a, t, c), dim=1)).sum(dim=1)


class ScoreHead(nn.Module):
    """Map fused (B,d) features to bounded (B,) scores. No padding mask applies."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.method = cfg.score_bound
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.head_hidden_size), nn.GELU(),
                                 nn.Dropout(cfg.dropout), nn.Linear(cfg.head_hidden_size, 1))
        nn.init.normal_(self.mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def bound(self, logits: Tensor) -> Tensor:
        # Smooth scaling retains gradients around the center unlike a clamp
        # outside its bounds; sigmoid/tanh gradients still shrink at extremes.
        if self.method == "tanh":
            midpoint = (MIN_SCORE + MAX_SCORE) / 2
            return midpoint + (MAX_SCORE - midpoint) * logits.tanh()
        return MIN_SCORE + (MAX_SCORE - MIN_SCORE) * logits.sigmoid()

    def forward(self, fused: Tensor) -> Tensor:
        return self.bound(self.mlp(fused).squeeze(-1))


class FrozenBatch(NamedTuple):
    audio: tuple[Tensor, ...]
    audio_valid: Tensor
    text: tuple[Tensor, ...]
    text_valid: Tensor


class GrammarScorer(nn.Module):
    """Score waveform (B,S) and token (B,T) batches with True=valid input masks."""

    def __init__(self, cfg: Config, audio_encoder: nn.Module, text_encoder: nn.Module, use_sample_mask: bool):
        super().__init__()
        self.audio = AudioStream(audio_encoder, cfg, use_sample_mask)
        self.text = TextStream(text_encoder, cfg)
        self.cross = CrossModalAttention(cfg)
        self.fusion = GatedFusion(cfg.d_model)
        self.head = ScoreHead(cfg)

    def train(self, mode: bool = True):
        super().train(mode)
        self.audio.encoder.eval()
        self.text.encoder.eval()
        return self

    def frozen(self, batch: dict) -> FrozenBatch:
        if not torch.equal(batch["audio_valid"], valid_mask(batch["audio_lengths"], batch["waveform"].size(1))):
            raise ValueError("Audio mask does not match the sample lengths")
        if not torch.equal(batch["text_valid"], valid_mask(batch["text_lengths"], batch["tokens"].size(1))):
            raise ValueError("Text mask does not match the token lengths")
        audio, audio_valid = self.audio.encode(batch["waveform"], batch["audio_lengths"])
        text = self.text.encode(batch["tokens"], batch["text_valid"])
        return FrozenBatch(audio, audio_valid, text, batch["text_valid"])

    def score_features(self, frozen: FrozenBatch) -> Tensor:
        audio, a = self.audio(frozen.audio, frozen.audio_valid)
        text, t = self.text(frozen.text, frozen.text_valid, frozen.text_valid.sum(1))
        c = self.cross(text, audio, frozen.text_valid, frozen.audio_valid)
        return self.head(self.fusion(a, t, c))

    def forward(self, batch: dict) -> Tensor:
        return self.score_features(self.frozen(batch))


def build_model(cfg: Config, extractor) -> GrammarScorer:
    from transformers import AutoModel

    audio, audio_loading = AutoModel.from_pretrained(
        cfg.audio_encoder, output_loading_info=True, **processor_options(cfg, cfg.audio_revision),
    )
    text, text_loading = AutoModel.from_pretrained(
        cfg.text_encoder, output_loading_info=True, **processor_options(cfg, cfg.text_revision),
    )
    if audio.config.model_type != "wav2vec2" or text.config.model_type != "bert":
        raise ValueError("The assignment requires wav2vec2 and BERT encoders")
    for name, loading in (("wav2vec2", audio_loading), ("BERT", text_loading)):
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError(f"{name} checkpoint did not restore all encoder weights: "
                             f"{loading.get('missing_keys')}, {loading.get('mismatched_keys')}")
    use_mask = bool(extractor.return_attention_mask) and audio.config.feat_extract_norm != "group"
    cfg.audio_revision = getattr(audio.config, "_commit_hash", None) or cfg.audio_revision
    cfg.text_revision = getattr(text.config, "_commit_hash", None) or cfg.text_revision
    return GrammarScorer(cfg, audio, text, use_mask)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}


class ValidationCache:
    """Hold detached clean per-layer outputs on CPU. Train features must stay live for augmentation."""

    def __init__(self):
        self.rows: dict[str, tuple[tuple[Tensor, ...], tuple[Tensor, ...]]] = {}

    def features(self, model: GrammarScorer, batch: dict) -> FrozenBatch:
        if model.training:
            raise ValueError("Frozen feature cache is for validation only")
        ids = batch["ids"]
        if any(sample_id not in self.rows for sample_id in ids):
            frozen = model.frozen(batch)
            for index, sample_id in enumerate(ids):
                audio = tuple(layer[index, frozen.audio_valid[index]].detach().cpu() for layer in frozen.audio)
                text = tuple(layer[index, frozen.text_valid[index]].detach().cpu() for layer in frozen.text)
                self.rows[sample_id] = (audio, text)
            return frozen
        audio_rows, text_rows = zip(*(self.rows[sample_id] for sample_id in ids), strict=True)
        device = batch["waveform"].device
        audio = tuple(layer.to(device) for layer in pad_hidden_rows(list(audio_rows)))
        text = tuple(layer.to(device) for layer in pad_hidden_rows(list(text_rows)))
        lengths = torch.tensor([row[0].size(0) for row in audio_rows], device=device)
        return FrozenBatch(audio, valid_mask(lengths, audio[0].size(1)), text, batch["text_valid"])


# 5. Loss

class LossTerms(NamedTuple):
    l1: Tensor
    mse: Tensor
    total: Tensor


def score_loss(predictions: Tensor, labels: Tensor, cfg: Config) -> LossTerms:
    if predictions.ndim != 1 or predictions.shape != labels.shape or not predictions.numel():
        raise ValueError("Predictions and labels must be matching nonempty vectors")
    l1, mse = F.l1_loss(predictions, labels), F.mse_loss(predictions, labels)
    return LossTerms(l1, mse, cfg.l1_weight * l1 + cfg.mse_weight * mse)


# 6. Optimizer and schedule

def build_optimizer(model: GrammarScorer, cfg: Config) -> torch.optim.AdamW:
    mixers = {id(model.audio.mix.logits), id(model.text.mix.logits)}
    fast = mixers | {id(p) for block in (model.fusion, model.head) for p in block.parameters()}
    no_decay = mixers | {id(p) for block in model.modules() if isinstance(block, nn.LayerNorm)
                         for p in block.parameters(recurse=False)}
    groups = {
        (family, decay): {"name": f"{family}/{'decay' if decay else 'no_decay'}", "params": [],
                          "lr": lr, "weight_decay": cfg.weight_decay if decay else 0.0}
        for family, lr in (("sequence", cfg.lr_seq), ("head", cfg.lr_head))
        for decay in (True, False)
    }
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            leaf = name.rsplit(".", 1)[-1]
            bias = leaf.startswith("bias") or leaf.endswith("_bias")
            family = "head" if id(parameter) in fast else "sequence"
            groups[(family, not (bias or id(parameter) in no_decay))]["params"].append(parameter)
    assigned = [id(p) for group in groups.values() for p in group["params"]]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if set(assigned) != trainable or len(assigned) != len(trainable):
        raise AssertionError("Optimizer partition must cover every trainable parameter exactly once")
    return torch.optim.AdamW(list(groups.values()))


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    if total_steps <= 0:
        raise ValueError("The LR scheduler needs at least one optimizer update")
    warmup_steps = min(total_steps - 1, round(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warmup_steps:
            # A positive first LR makes the first visible optimizer update meaningful.
            return (step + 1) / (warmup_steps + 1)
        progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# 7. Pooled metrics

def pooled_metrics(predictions: Tensor, labels: Tensor) -> dict[str, float]:
    if predictions.ndim != 1 or predictions.shape != labels.shape or not predictions.numel():
        raise ValueError("Metrics need matching nonempty vectors")
    predictions, labels = predictions.double(), labels.double()
    if not (predictions.isfinite().all() and labels.isfinite().all()):
        raise ValueError("Metrics received nonfinite values")
    error = predictions - labels
    centered_predictions = predictions - predictions.mean()
    centered_labels = labels - labels.mean()
    denom = centered_predictions.norm() * centered_labels.norm()
    pearson = (centered_predictions @ centered_labels / denom).clamp(-1, 1).item() if denom > 0 else math.nan
    mse = error.square().mean().item()
    return {"pearson": pearson, "rmse": math.sqrt(mse), "l1": error.abs().mean().item(), "mse": mse}


def prediction_summary(predictions: Tensor) -> str:
    return (f"pred_min={predictions.min().item():.6f} pred_max={predictions.max().item():.6f} "
            f"pred_std={predictions.std(unbiased=False).item():.6f}")


# 8. Training, evaluation, checkpointing, entry point

def train_one_epoch(model: GrammarScorer, loader: DataLoader, optimizer, scheduler, cfg: Config,
                    device: torch.device, epoch: int) -> dict[str, float]:
    from tqdm import tqdm

    model.train()
    loader.dataset.epoch = epoch
    optimizer.zero_grad(set_to_none=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    totals = torch.zeros(3, dtype=torch.float64)
    seen = accumulated = updates = 0
    norm_sum = 0.0
    progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", unit="batch")
    for step, batch in enumerate(progress, start=1):
        batch = move_batch(batch, device)
        labels = batch["labels"]
        if labels is None:
            raise ValueError("Training batches require labels")
        terms = score_loss(model(batch), labels, cfg)
        if not torch.isfinite(terms.total):
            raise FloatingPointError("Nonfinite training loss")
        count = labels.numel()
        (terms.total * count).backward()
        totals += torch.tensor([term.item() for term in terms], dtype=torch.float64) * count
        seen += count
        accumulated += count
        if step % cfg.grad_accum_steps == 0 or step == len(loader):
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated)
            norm = nn.utils.clip_grad_norm_(parameters, cfg.grad_clip or math.inf, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            norm_sum += norm.item()
            updates += 1
            accumulated = 0
            if epoch == 0 and updates == 1:
                tqdm.write(f"FIRST_UPDATE epoch=1 batch={step} loss={terms.total.item():.6f} "
                           f"grad_norm={norm.item():.6f}")
        progress.set_postfix(loss=f"{terms.total.item():.4f}", updates=updates)
    if not seen or not updates:
        raise ValueError("Training epoch contained no optimizer updates")
    l1, mse, total = (totals / seen).tolist()
    return {"l1": l1, "mse": mse, "total": total, "grad_norm": norm_sum / updates, "updates": updates}


@torch.no_grad()
def evaluate(model: GrammarScorer, loader: DataLoader, device: torch.device,
             cache: ValidationCache | None = None) -> tuple[list[str], Tensor, Tensor | None]:
    model.eval()
    ids, predictions, targets = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        scores = model(batch) if cache is None else model.score_features(cache.features(model, batch))
        if not scores.isfinite().all():
            raise FloatingPointError("Nonfinite prediction during evaluation")
        ids.extend(batch["ids"])
        predictions.append(scores.cpu())
        if batch["labels"] is not None:
            targets.append(batch["labels"].cpu())
    if not predictions:
        raise ValueError("Evaluation received no batches")
    return ids, torch.cat(predictions), torch.cat(targets) if targets else None


def score_and_export(model: GrammarScorer, records: list[Record], cfg: Config, extractor, tokenizer,
                     device: torch.device, path: Path, *, metrics_name: str = "METRICS") -> None:
    """Score the requested manifest in order and atomically write its predictions."""
    records = resolve_transcripts(records, cfg)
    dataset = WavDataset(records, cfg, extractor, tokenizer, training=False)
    ids, predictions, labels = evaluate(model, make_loader(dataset, cfg, shuffle=False), device)
    if ids != [record.sample_id for record in records]:
        raise AssertionError("Inference output order differs from the manifest")

    path.parent.mkdir(parents=True, exist_ok=True)
    truths = labels.tolist() if labels is not None else [""] * len(ids)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(("sample_id", "true_score", "pred_score"))
        writer.writerows(zip(ids, truths, predictions.tolist(), strict=True))
    os.replace(temp, path)

    if labels is None:
        print(f"{metrics_name} unavailable: manifest has no true scores", flush=True)
    else:
        metrics = pooled_metrics(predictions, labels)
        print(metrics_name + " " + " ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)
    print(f"PREDICTION_SPREAD {prediction_summary(predictions)}", flush=True)
    print(f"PREDICTIONS rows={len(ids)} path={path}", flush=True)


def save_checkpoint(path: Path, model: GrammarScorer, cfg: Config, split: dict,
                    epoch: int, best_metrics: dict, current_metrics: dict) -> None:
    """Save only trainable weights. Frozen weights reload from checkpoint IDs and revisions."""
    payload = {"format_version": 1, "config": asdict(cfg), "split": split, "epoch": epoch,
               "best_metrics": best_metrics, "metrics": current_metrics,
               "metadata": {"torch_version": str(torch.__version__), "sample_rate": SAMPLE_RATE,
                            "score_range": (MIN_SCORE, MAX_SCORE), "weights": "trainable_only"},
               "trainable": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}}
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


@torch.no_grad()
def load_trainable(model: GrammarScorer, checkpoint: dict) -> None:
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    saved = checkpoint["trainable"]
    if saved.keys() != parameters.keys():
        raise ValueError("Checkpoint trainable parameter names do not match the reconstructed architecture")
    for name, parameter in parameters.items():
        if saved[name].shape != parameter.shape:
            raise ValueError(f"Checkpoint shape mismatch for {name}")
        parameter.copy_(saved[name])


def print_parameter_groups(model: GrammarScorer, optimizer) -> None:
    counts = Counter()
    for parameter in model.parameters():
        counts[parameter.requires_grad] += parameter.numel()
    print(f"PARAMETERS frozen={counts[False]:,} trainable={counts[True]:,}", flush=True)
    for group in optimizer.param_groups:
        size = sum(p.numel() for p in group["params"])
        print(f"GROUP {group['name']} parameters={size:,} tensors={len(group['params'])} "
              f"lr={group['lr']:.6g} weight_decay={group['weight_decay']:.6g}", flush=True)


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config(argv)
    print("RESOLVED_CONFIG " + json.dumps(asdict(cfg), sort_keys=True), flush=True)
    seed_everything(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    device = torch.device(cfg.device)
    records = read_manifest(cfg, "train", require_labels=True)
    test_records = read_manifest(cfg, "test")
    split = make_split(records, cfg)
    train_indices, val_indices = split["train_indices"], split["val_indices"]
    print(f"DATA labeled={len(records)} train={len(train_indices)} validation={len(val_indices)} "
          f"split={split['strategy']}", flush=True)
    selected = resolve_transcripts([records[i] for i in train_indices + val_indices], cfg)
    # A cold Whisper load can advance RNG state. Init training independently of cache hits.
    seed_everything(cfg.seed)
    extractor, tokenizer = load_processors(cfg)
    model = build_model(cfg, extractor).to(device)
    train_data = WavDataset(selected[:len(train_indices)], cfg, extractor, tokenizer, training=True)
    val_data = WavDataset(selected[len(train_indices):], cfg, extractor, tokenizer, training=False)
    train_loader = make_loader(train_data, cfg, shuffle=True)
    val_loader = make_loader(val_data, cfg, shuffle=False)
    cache = ValidationCache() if cfg.cache_features else None
    optimizer = build_optimizer(model, cfg)
    print_parameter_groups(model, optimizer)
    total_steps = math.ceil(len(train_loader) / cfg.grad_accum_steps) * cfg.epochs
    scheduler = build_scheduler(optimizer, total_steps, cfg.warmup_ratio)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config.json", asdict(cfg))
    atomic_json(output / "split.json", split)

    train_targets = torch.tensor([records[i].label for i in train_indices], dtype=torch.float64)
    val_targets = torch.tensor([records[i].label for i in val_indices], dtype=torch.float64)
    baseline = pooled_metrics(torch.full_like(val_targets, train_targets.mean()), val_targets)
    print(f"BASELINE train_mean={train_targets.mean():.6f} val_rmse={baseline['rmse']:.6f}", flush=True)
    best: dict = {}
    for epoch in range(cfg.epochs):
        start = time.perf_counter()
        summary = train_one_epoch(model, train_loader, optimizer, scheduler, cfg, device, epoch)
        _, predictions, labels = evaluate(model, val_loader, device, cache)
        if labels is None:
            raise ValueError("Validation requires labels")
        metrics = pooled_metrics(predictions, labels)
        metric_record = {"epoch": epoch + 1, **metrics}
        if not best or metrics["rmse"] < best["rmse"]:
            best = metric_record
            if cfg.save_best:
                save_checkpoint(output / cfg.best_checkpoint_name, model, cfg, split, epoch + 1, best, metrics)
        lrs = ",".join(f"{group['lr']:.6g}" for group in optimizer.param_groups)
        print(f"EPOCH {epoch + 1:02d} train_l1={summary['l1']:.6f} train_mse={summary['mse']:.6f} "
              f"train_total={summary['total']:.6f} grad_norm={summary['grad_norm']:.6f} "
              f"val_pearson={metrics['pearson']:.6f} val_rmse={metrics['rmse']:.6f} "
              f"lr_next=[{lrs}] updates={summary['updates']} seconds={time.perf_counter() - start:.2f}", flush=True)
        print(f"VAL_SPREAD epoch={epoch + 1} {prediction_summary(predictions)} "
              f"target_std={labels.std(unbiased=False).item():.6f}", flush=True)
    save_checkpoint(output / cfg.checkpoint_name, model, cfg, split, cfg.epochs, best, metrics)
    print(f"CHECKPOINT {output / cfg.checkpoint_name}", flush=True)
    test_checkpoint = output / (cfg.best_checkpoint_name if cfg.save_best else cfg.checkpoint_name)
    if cfg.save_best:
        load_trainable(model, torch.load(test_checkpoint, map_location="cpu", weights_only=True))
    print(f"TEST checkpoint={test_checkpoint} clips={len(test_records)}", flush=True)
    score_and_export(model, test_records, cfg, extractor, tokenizer, device,
                     output / cfg.test_predictions_name, metrics_name="TEST_METRICS")


if __name__ == "__main__":
    main()
