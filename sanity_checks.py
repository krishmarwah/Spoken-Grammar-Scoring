"""Run CPU checks with small HF encoders, or use --real_encoders for pretrained weights."""
from __future__ import annotations

import argparse
import csv
import math
import tempfile
import traceback
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from torch import nn
from torch.utils.data import Dataset, get_worker_info

from train import (Collate, Config, GrammarScorer, Record, ValidationCache, WavDataset,
                   add_gaussian_noise, apply_gain, augment_audio, build_model, build_optimizer,
                   build_scheduler, load_processors, load_trainable, make_loader, pooled_metrics,
                   read_audio, read_manifest, resolve_transcripts, save_checkpoint, score_loss, seed_everything,
                   transcript_repetition)


class IdentityExtractor:
    def __call__(self, waveform, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(input_values=torch.from_numpy(waveform)[None, :])


class ExampleTokenizer:
    pad_token_id = 0

    def __call__(self, transcript, **kwargs):
        return {"input_ids": [1, 2, 3]}


class WorkerFixture(Dataset):
    """Run the production Dataset and expose RNG traces for both workers."""

    def __init__(self, dataset: WavDataset):
        self.dataset = dataset
        self.tokenizer = dataset.tokenizer

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        import random
        result = self.dataset[index]
        result["id"] = (result["id"], get_worker_info().id, torch.rand(()).item(),
                        random.random(), np.random.random())
        return result


def construct(cfg: Config, real: bool) -> GrammarScorer:
    if real:
        extractor, _ = load_processors(cfg)
        return build_model(cfg, extractor)
    from transformers import BertConfig, BertModel, Wav2Vec2Config, Wav2Vec2Model

    audio_config = Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32,
        conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 8),
        num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
    )
    text_config = BertConfig(vocab_size=128, hidden_size=16, num_hidden_layers=2,
                             num_attention_heads=4, intermediate_size=32)
    return GrammarScorer(cfg, Wav2Vec2Model(audio_config), BertModel(text_config), False)


def examples(size: int = 8) -> list[dict]:
    g = torch.Generator().manual_seed(41)
    return [{"id": str(i), "waveform": torch.randn(2400 + i * 160, generator=g),
             "tokens": torch.randint(5, 120, (3 + i,), generator=g),
             "label": 1.5 + 3 * i / 7}
            for i in range(size)]


def padding_invariance(model: GrammarScorer) -> None:
    collate = Collate(0)
    items = examples()
    alone = collate(items[:1])
    combined = collate([items[0], items[-1]])
    model.eval()
    with torch.no_grad():
        expected = model(alone)[0]
        observed = model(combined)
        torch.testing.assert_close(expected, observed[0], rtol=1e-5, atol=1e-6)
        features = model.frozen(combined)
        audio = tuple(state.masked_fill(~features.audio_valid.unsqueeze(-1), 1e4) for state in features.audio)
        text = tuple(state.masked_fill(~features.text_valid.unsqueeze(-1), -1e4) for state in features.text)
        altered = features._replace(audio=audio, text=text)
        torch.testing.assert_close(observed, model.score_features(altered), rtol=1e-5, atol=1e-6)
        cache = ValidationCache()
        model.score_features(cache.features(model, combined))
        torch.testing.assert_close(expected, model.score_features(cache.features(model, alone))[0],
                                   rtol=1e-5, atol=1e-6)
        try:
            model.score_features(features._replace(audio_valid=torch.zeros_like(features.audio_valid)))
        except ValueError:
            pass
        else:
            raise AssertionError("All-masked rows must be rejected")


def frozen_encoders(model: GrammarScorer, batch: dict) -> None:
    model.zero_grad(set_to_none=True)
    model.train()
    encoders = (model.audio.encoder, model.text.encoder)
    assert all(not encoder.training for encoder in encoders)
    assert all(not p.requires_grad for encoder in encoders for p in encoder.parameters())
    one, two = model.frozen(batch), model.frozen(batch)
    for layer_one, layer_two in zip(one.audio + one.text, two.audio + two.text, strict=True):
        assert not layer_one.requires_grad
        torch.testing.assert_close(layer_one, layer_two, rtol=0, atol=0)
    model.score_features(one).sum().backward()
    assert all(p.grad is None for encoder in encoders for p in encoder.parameters())
    assert all(layer.logits.grad is not None and layer.logits.grad.abs().sum() > 0
               for layer in (model.audio.mix, model.text.mix))


def layer_and_gate(model: GrammarScorer, width: int) -> None:
    for mixer in (model.audio.mix, model.text.mix):
        weights = mixer.logits.softmax(0)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        states = tuple(torch.full((2, 3, 4), float(i)) for i in range(weights.numel()))
        torch.testing.assert_close(mixer(states), torch.full((2, 3, 4), (weights.numel() - 1) / 2))
    a, t, c = (torch.full((2, width), scalar) for scalar in (1.0, 3.0, 5.0))
    weights = model.fusion.weights(a, t, c)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(a))
    torch.testing.assert_close(model.fusion(a, t, c), t)
    with torch.no_grad():
        model.fusion.gate.bias[0] = 50
        model.fusion.gate.bias[2 * width + 1] = 50
        result = model.fusion(a, t, c)
        torch.testing.assert_close(result[:, 0], a[:, 0])
        torch.testing.assert_close(result[:, 1], c[:, 1])
        model.fusion.gate.bias.zero_()


def score_bounds(model: GrammarScorer) -> None:
    logits = torch.tensor([-1e6, -5, 0, 5, 1e6], requires_grad=True)
    values = model.head.bound(logits)
    assert ((values >= 1) & (values <= 5)).all() and values[2] == 3
    values.sum().backward()
    assert logits.grad[2] > 0 and logits.grad.isfinite().all()


def optimizer_groups(model: GrammarScorer, cfg: Config) -> None:
    groups = build_optimizer(model, cfg).param_groups
    assert len(groups) == 4 and len({g["name"] for g in groups}) == 4
    seen = [id(p) for group in groups for p in group["params"]]
    assert len(seen) == len(set(seen)) and set(seen) == {id(p) for p in model.parameters() if p.requires_grad}
    membership = {id(p): group for group in groups for p in group["params"]}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert id(parameter) not in membership
            continue
        group = membership[id(parameter)]
        fast = name.startswith(("fusion.", "head.")) or name.endswith("mix.logits")
        no_decay = any(part in name for part in ("bias", ".norm", "mix.logits"))
        assert group["lr"] == (cfg.lr_head if fast else cfg.lr_seq), name
        assert group["weight_decay"] == (0.0 if no_decay else 0.01), name


def scheduler_updates(cfg: Config) -> None:
    from train import train_one_epoch
    from torch.utils.data import DataLoader

    class TinyTrainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.score = nn.Parameter(torch.tensor(2.5))

        def forward(self, batch):
            return self.score.expand_as(batch["labels"])

    model = TinyTrainModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    schedule = build_scheduler(optimizer, total_steps=3, warmup_ratio=1 / 3)
    assert math.isclose(optimizer.param_groups[0]["lr"], 0.05)

    rates = []
    handle = optimizer.register_step_pre_hook(lambda *_: rates.append(optimizer.param_groups[0]["lr"]))
    class EpochSamples(list):
        epoch = 0

    loader = DataLoader(EpochSamples(examples(5)), batch_size=1, collate_fn=Collate(0))
    result = train_one_epoch(model, loader, optimizer, schedule, replace(cfg, grad_accum_steps=2),
                             torch.device("cpu"), epoch=1)
    handle.remove()
    torch.testing.assert_close(torch.tensor(rates), torch.tensor([0.05, 0.1, 0.05]))
    assert result["updates"] == 3 and schedule.last_epoch == 3 and optimizer.param_groups[0]["lr"] == 0.0


def augment_and_workers(cfg: Config, root: Path) -> None:
    audio = np.sin(np.arange(16_000, dtype=np.float32) * 0.03)
    for seed in range(12):
        rng = np.random.default_rng(seed)
        gain, snr = rng.uniform(-6, 6), rng.uniform(15, 30)
        scaled = apply_gain(audio, gain)
        result = add_gaussian_noise(scaled, snr, rng)
        gain_measured = 20 * np.log10(np.linalg.norm(scaled) / np.linalg.norm(audio))
        snr_measured = 20 * np.log10(np.linalg.norm(scaled) / np.linalg.norm(result - scaled))
        assert -6 <= gain_measured <= 6 and 15 <= snr_measured <= 30
        np.testing.assert_allclose([gain_measured, snr_measured], [gain, snr], atol=1e-4)
        np.testing.assert_array_equal(result, augment_audio(audio, cfg, np.random.default_rng(seed)))
    assert not add_gaussian_noise(np.zeros(400, dtype=np.float32), 20, np.random.default_rng(0)).any()

    path = root / "example.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(np.asarray(audio * 8000, dtype="<i2").tobytes())
    records = [Record(str(i), "train", path, 2.5, "A test utterance") for i in range(8)]
    cfg = replace(cfg, max_audio_sec=0.05, batch_size=2, num_workers=2)
    validation = WavDataset(records, cfg, IdentityExtractor(), ExampleTokenizer(), training=False)
    torch.testing.assert_close(validation[0]["waveform"], validation[1]["waveform"], rtol=0, atol=0)
    assert validation[0]["waveform"].numel() == 800

    def worker_run(run_cfg: Config):
        dataset = WavDataset(records, run_cfg, IdentityExtractor(), ExampleTokenizer(), training=True)
        return list(make_loader(WorkerFixture(dataset), run_cfg, shuffle=True))

    one, two = worker_run(cfg), worker_run(cfg)
    assert [batch["ids"] for batch in one] == [batch["ids"] for batch in two]
    for first, second in zip(one, two, strict=True):
        torch.testing.assert_close(first["waveform"], second["waveform"], rtol=0, atol=0)
    left, right = one[:2]
    assert left["ids"][0][1] != right["ids"][0][1]
    assert all(left["ids"][0][i] != right["ids"][0][i] for i in (2, 3, 4))
    assert not torch.equal(left["waveform"][0], right["waveform"][0])
    train = WavDataset(records, cfg, IdentityExtractor(), ExampleTokenizer(), training=True)
    initial = train[0]["waveform"]
    train.epoch = 1
    assert not torch.equal(initial, train[0]["waveform"])


def metric_agreement() -> None:
    rng = np.random.default_rng(90)
    p, y = rng.normal(size=(2, 45))
    metrics = pooled_metrics(torch.from_numpy(p), torch.from_numpy(y))
    assert math.isclose(metrics["pearson"], pearsonr(p, y).statistic, abs_tol=1e-12)
    assert math.isclose(metrics["rmse"], np.sqrt(np.mean((p - y) ** 2)), abs_tol=1e-12)
    assert math.isnan(pooled_metrics(torch.zeros(45), torch.from_numpy(y))["pearson"])


def overfit_batch(model: GrammarScorer, batch: dict, cfg: Config) -> None:
    model.train()
    features = model.frozen(batch)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.008)
    labels = batch["labels"]
    start = score_loss(model.score_features(features), labels, cfg).total.item()
    for _ in range(75):
        optimizer.zero_grad(set_to_none=True)
        prediction = model.score_features(features)
        score_loss(prediction, labels, cfg).total.backward()
        optimizer.step()
    with torch.no_grad():
        prediction = model.score_features(features)
        final = score_loss(prediction, labels, cfg).total.item()
        rmse = pooled_metrics(prediction, labels)["rmse"]
    assert final < 0.07 and final < start / 7 and rmse < 0.12, (start, final, rmse)
    print(f"  single batch weighted loss {start:.6f} -> {final:.6f}, RMSE={rmse:.6f}", flush=True)


def checkpoint_roundtrip(model: GrammarScorer, batch: dict, cfg: Config, root: Path, real: bool) -> None:
    model.eval()
    with torch.no_grad():
        expected = model(batch)
    path = root / "roundtrip.pt"
    save_checkpoint(path, model, cfg, {"val_ids": ["0"]}, 1, {"rmse": 0.1}, {"rmse": 0.1})
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    seed_everything(cfg.seed)
    reloaded = construct(Config(**checkpoint["config"]), real).eval()
    load_trainable(reloaded, checkpoint)
    with torch.no_grad():
        torch.testing.assert_close(expected, reloaded(batch), rtol=0, atol=0)


def invalid_audio_and_aliases(cfg: Config, root: Path) -> None:
    cfg = replace(cfg, data_dir=str(root), train_manifest="train.csv")
    path = root / "audios" / "train" / "clip.wav"
    path.parent.mkdir(parents=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(1_600))
    try:
        read_audio(path, cfg)
    except ValueError as error:
        assert "silent" in str(error)
    else:
        raise AssertionError("A silent waveform passed the audio input guard")

    (root / "train.csv").write_text("filename,label\nclip,2.5\nclip.wav,2.5\n", encoding="utf-8")
    try:
        read_manifest(cfg, "train", require_labels=True)
    except ValueError as error:
        assert "already listed" in str(error)
    else:
        raise AssertionError("Two spellings of the same audio path were accepted")


def transcript_cache_compatibility(cfg: Config, root: Path) -> None:
    original = "I went to the park. " * 32
    repaired = "I went to the park and met my friends before taking the bus home."
    punctuation_loop = repaired + " . . . . . ."
    assert transcript_repetition(original)[0] > 0.4
    assert transcript_repetition(repaired)[0] == 0
    cfg = replace(cfg, data_dir=str(root), transcript_csv="transcripts.csv", auto_transcribe=False)
    cap = round(cfg.max_audio_sec * 16000)
    path = root / cfg.transcript_csv
    base = ("train", "clip", cap)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "sample_id", "max_audio_samples", "transcript",
                         "asr_encoder", "asr_revision", "asr_decoding"))
        writer.writerow((*base, original, cfg.asr_encoder, cfg.asr_revision, ""))
        writer.writerow((*base, punctuation_loop, cfg.asr_encoder, cfg.asr_revision, "overlap_retry"))
    record = Record("clip", "train", root / "clip.wav", 2.5)
    assert resolve_transcripts([record], cfg)[0].transcript == repaired
    raw = replace(cfg, asr_clean_punctuation_runs=False)
    assert resolve_transcripts([record], raw)[0].transcript == punctuation_loop
    legacy = replace(raw, asr_retry_repetitions=False)
    assert resolve_transcripts([record], legacy)[0].transcript == original.strip()
    manual = replace(record, transcript="Manually supplied transcript.....")
    assert resolve_transcripts([manual], cfg)[0].transcript == manual.transcript


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real_encoders", action="store_true", help="Also exercise real pretrained encoders")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    cfg = Config(seed=11, d_model=24, gru_hidden_size=12, transformer_ffn_dim=48,
                 head_hidden_size=24, dropout=0.0, local_files_only=args.local_files_only)
    torch.set_num_threads(2)
    seed_everything(cfg.seed)
    model = construct(cfg, args.real_encoders)
    batch = Collate(0)(examples())
    failures = 0
    with tempfile.TemporaryDirectory(prefix="shl-checks-") as directory:
        root = Path(directory)
        checks = [
            ("Padding invariance and clean validation cache", lambda: padding_invariance(model)),
            ("Frozen encoders stay frozen and deterministic", lambda: frozen_encoders(model, batch)),
            ("Layer and gate softmax axes", lambda: layer_and_gate(model, cfg.d_model)),
            ("Score bounds and midpoint gradient", lambda: score_bounds(model)),
            ("Four optimizer groups and decay exclusions", lambda: optimizer_groups(model, cfg)),
            ("Warmup, cosine and gradient accumulation", lambda: scheduler_updates(cfg)),
            ("Gain, SNR, eval and two-worker reproducibility", lambda: augment_and_workers(cfg, root)),
            ("Reject silent audio and repeated audio paths", lambda: invalid_audio_and_aliases(cfg, root)),
            ("Pooled metrics and constant predictions", metric_agreement),
            ("ASR repetition detector and cache compatibility", lambda: transcript_cache_compatibility(cfg, root)),
            ("Overfit eight samples", lambda: overfit_batch(model, batch, cfg)),
            ("Checkpoint round-trip", lambda: checkpoint_roundtrip(model, batch, cfg, root, args.real_encoders)),
        ]
        for name, check in checks:
            try:
                check()
            except Exception:
                print(f"FAIL {name}", flush=True)
                traceback.print_exc()
                failures += 1
            else:
                print(f"PASS {name}", flush=True)
    print(f"RESULT {len(checks) - failures}/{len(checks)} passed", flush=True)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
