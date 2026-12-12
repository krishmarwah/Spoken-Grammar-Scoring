"""Run SHL inference using the configuration and split saved by train.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from train import Config, build_model, load_processors, load_trainable, read_manifest, score_and_export


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir")
    parser.add_argument("--out", default="preds.csv")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--max_audio_sec", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("test", "validation"), default="test",
                        help="Use supplied test manifest or the checkpoint's labeled holdout")
    parser.add_argument("--ffmpeg", help="System FFmpeg path on this machine")
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved_config = dict(checkpoint["config"])
    # Legacy checkpoints keep the transcript preprocessing used at training time.
    saved_config.setdefault("asr_retry_repetitions", False)
    saved_config.setdefault("asr_clean_punctuation_runs", False)
    cfg = Config(**saved_config)
    for name in ("data_dir", "batch_size", "max_audio_sec", "device", "ffmpeg", "num_workers", "local_files_only"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    cfg.augment = False
    cfg.validate()
    torch.set_num_threads(cfg.cpu_threads)
    device = torch.device(cfg.device)
    validation = args.split == "validation"
    records = read_manifest(cfg, "train" if validation else "test", require_labels=validation)
    if validation:
        selected_ids = set(checkpoint["split"]["val_ids"])
        records = [record for record in records if record.sample_id in selected_ids]
        if len(records) != len(selected_ids):
            raise ValueError("Current train manifest is missing saved validation IDs")
    extractor, tokenizer = load_processors(cfg)
    model = build_model(cfg, extractor).to(device)
    load_trainable(model, checkpoint)
    score_and_export(model, records, cfg, extractor, tokenizer, device, Path(args.out))


if __name__ == "__main__":
    main()
