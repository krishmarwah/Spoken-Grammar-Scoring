# Spoken-Grammar-Scoring
# Spoken Grammar Scoring

A CPU-first PyTorch pipeline that predicts a continuous grammar score on the original 1–5 scale. Training uses the supplied labeled clips and a saved validation split. Inference accepts the supplied unlabeled manifest or the saved labeled holdout.

## Setup

Use Python 3.10 or newer in an environment with current PyTorch and Transformers. Install FFmpeg as a system executable for the AAC/MP4 source recordings. 16-bit PCM WAV decoding uses the Python standard library and SciPy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch transformers numpy scipy tqdm
ffmpeg -version
```

On macOS with Homebrew, install FFmpeg with `brew install ffmpeg`. On Debian or Ubuntu, use `sudo apt-get install ffmpeg`. Use `--ffmpeg /path/to/ffmpeg` if the executable is outside your PATH. The first run downloads public model weights. Once they are cached, use `--local_files_only` for an offline run.

Place the extracted assignment data in `dataset/`.

```text
dataset/
  audios/train/<filename>.wav
  audios/test/<filename>.wav
  csvs/train.csv                  filename,label
  csvs/test.csv                   filename
  csvs/transcripts.csv            generated on first use
```

The supplied files have 68 labeled training rows and 32 unlabeled test rows. Training labels include half-points. The three most frequent scores are 3.0 (25 clips), 2.0 (15), and 2.5 (12). Input headers include mixed sample rates, stereo recordings, and 25 MP4 files with `.wav` suffixes. The loader decodes by container, downmixes and resamples, and caps the first `max_audio_sec` seconds. Across the labeled clips, durations range from 23.78 to 61.02 seconds before capping, with a 52.59-second median.

There are no supplied transcripts. The first run uses Whisper locally on the same clean capped window as the audio branch and writes a CSV cache. The cache keys include split, sample ID, cutoff in samples, ASR model, and revision. When a generated transcript contains many repeated four-word sequences, the default retries it with overlapping 20-second windows. The cache retains the original so older checkpoints can reproduce their inputs. To supply transcripts yourself, use a CSV with `split,sample_id,max_audio_samples,transcript` and pass `--transcript_csv PATH --no-auto_transcribe` to training. A manifest's optional `transcript` column takes precedence and should contain the same capped window. Set the appropriate cutoff when using manual transcripts. For a 60-second cap, use `960000` as the cutoff key, including for clips shorter than 60 seconds.

## Data inspection and preprocessing

Run the audit after transcripts are cached. It uses the training Dataset and processors, checks the saved split and original archive, and writes per-clip metadata and split summaries to `runs/data_audit.json`. FFprobe comes with FFmpeg.

```bash
python3 inspect_data.py --config runs/default/config.json \
  --split-json runs/default/split.json --archive 'dataset 1.zip'
```

| Check | Result on the supplied files |
|---|---|
| Archive and manifests | All 100 audio files and both source manifests match the ZIP. Every manifest row has an audio file. |
| Audio formats | 75 PCM WAV, 25 AAC in MP4, and 9 stereo. Source rates span 8–48 kHz. Only 12 are already mono 16 kHz PCM WAV. |
| Split and labels | 54 training, 14 validation, and 32 unlabeled test clips. A score of 3.0 accounts for 25 of 68 labeled clips. The holdout has no 4.5 or 5.0 scores. |
| Duration | Median source duration is 45.11 s for training, 60.06 s for validation, and 45.06 s for test. A 60-second cap trims 43 clips. |
| Duplicate recordings | Zero exact decoded duplicates. Four cross-cohort pairs shared a filename stem. Their tested waveform excerpts and transcripts did not match. Speaker-level overlap remains unknown because speaker IDs are unavailable. |
| Transcripts | All 100 have a selected transcript. Five training clips use the repetition retry. One retry still contained a long punctuation loop, so punctuation cleanup reduced its BERT input from 503 to 58 tokens while preserving its words. All 100 selected transcripts fit the 256-token cap after cleanup. |

The Dataset decodes by container, converts to mono 16 kHz float32, takes the first configured number of seconds, and normalizes each waveform with the wav2vec processor. Random gain and Gaussian noise apply only to training audio, before normalization. BERT receives the selected transcript from the same clean audio window. Padding is added per batch, and masks retain the true sample and token lengths. The loader rejects entirely silent, empty, or nonfinite audio and repeated paths in a manifest. Original recordings and cached transcript variants remain available.

## Commands

```bash
# Eight labeled clips, a four-second cap, one CPU epoch, then test predictions
python3 train.py --smoke

# All labeled clips, up to 60 seconds, three CPU epochs, then test predictions
python3 train.py
open runs/default/Predictions.csv

# Labeled holdout inference with metrics
python3 test.py --checkpoint runs/default/best.pt \
  --split validation --out runs/default/holdout.csv

# Rerun test inference from a saved checkpoint
python3 test.py --checkpoint runs/default/best.pt --out preds.csv

# Override fields on a named preset and set a separate output directory
python3 train.py --config cpu_fast --lr_seq 2e-4 --l1_weight 0.7 \
  --mse_weight 0.3 --output_dir runs/cpu_custom

# JSON file takes precedence over defaults. Explicit flags take precedence over both.
python3 train.py --config runs/default/config.json --epochs 1 --output_dir runs/recheck

# Small sequential learning-rate sweep with a shared transcript cache
for lr in 0.0002 0.0003 0.0005; do
  python3 train.py --config cpu_fast --lr_seq "$lr" --output_dir "runs/lr_$lr"
done

# Fixtures and real pretrained verification
python3 sanity_checks.py
python3 sanity_checks.py --real_encoders --local_files_only
```

Training emits `FIRST_UPDATE` when the first optimizer update completes and an `EPOCH` line with all three losses, mean pre-clip gradient norm, pooled validation metrics, next-update learning rates, and elapsed time. The output directory contains `config.json`, `split.json`, `last.pt`, and optionally `best.pt`. After training, it scores every clip in the test manifest and writes `Predictions.csv` in that same directory. It uses the best validation checkpoint when enabled and the last epoch otherwise. The smoke run also writes this file using its shorter audio cutoff. Test clips may need transcription the first time at each cutoff.

For standalone inference, `test.py` reloads the pretrained encoders and saved trainable weights. Both commands export `sample_id,true_score,pred_score` in manifest order. When the test CSV includes labels, they report metrics. The supplied test labels are absent, so those CSV cells are blank and metrics are reported as unavailable.

## Design decisions

| Decision | Rationale |
|---|---|
| Audio and text encoders | wav2vec 2.0 Base and four-layer BERT remain frozen and in eval mode. Each learned mixture includes the encoder input embedding and every Transformer block output. Encode unpadded audio before batching its frames to avoid padding affecting the frozen group-norm encoder. |
| Compact sequence modules | Width 128, one four-head audio Transformer layer, and a packed bidirectional GRU with 64 units per direction keep the trainable capacity and CPU work modest. |
| Pooling and fusion | Audio uses masked attention pooling. Text uses masked mean plus max. Text-to-audio attention uses audio key masking and text pooling. Gate weights normalize over the three sources for every feature. |
| Score bounds | `1 + 4 * sigmoid(z)` yields a bounded score and has slope 1 at the center. Its gradients shrink near the boundaries. The optional `tanh` bound is also smooth. |
| Loss | Defaults to `0.5 * L1 + 0.5 * MSE` on raw 1–5 scores. Each loss contributes equally at a one-point error, and MSE emphasizes larger misses. |
| Optimizer and warmup | The sequence modules start at `3e-4`. Layer mixers, gate, and head start at `1e-3`. A 10% warmup avoids the largest LR at the first update. The scheduler advances once per optimizer update, including partial accumulation windows. |
| Duration | The default is 60 seconds to preserve the scored response. The 30-second `cpu_fast` preset reduces attention work. The four-second smoke excerpt is for functional verification. |
| Caching | Clean validation hidden states can be cached in memory with `--cache_features`. Layer mixtures remain trainable. Training audio is read and encoded live so the waveform augmentation changes each epoch. |

## Verification evidence

The smoke run, inference, and sanity checks were exercised on CPU with the real pretrained wav2vec 2.0 and BERT encoders, two DataLoader workers, and local Whisper. The loader decoded all 100 supplied clips. The logs below omit model loading and progress bars. Verified with Python 3.14, PyTorch 2.14.0, and Transformers 5.27.1.

**Pretrained CPU sanity checks**

```text
PASS Padding invariance and clean validation cache
PASS Frozen encoders stay frozen and deterministic
PASS Layer and gate softmax axes
PASS Score bounds and midpoint gradient
PASS Four optimizer groups and decay exclusions
PASS Warmup, cosine and gradient accumulation
PASS Gain, SNR, eval and two-worker reproducibility
PASS Pooled metrics and constant predictions
  single batch weighted loss 0.910738 -> 0.013365, RMSE=0.031244
PASS Overfit eight samples
PASS Checkpoint round-trip
RESULT 10/10 passed
```

**CPU smoke run**

```text
DATA labeled=68 train=6 validation=2 split=coarse score bands
PARAMETERS frozen=105,542,272 trainable=593,812
GROUP sequence/decay parameters=434,304 tensors=14 lr=0.0003 weight_decay=0.01
GROUP sequence/no_decay parameters=3,329 tensors=20 lr=0.0003 weight_decay=0
GROUP head/decay parameters=155,712 tensors=3 lr=0.001 weight_decay=0.01
GROUP head/no_decay parameters=467 tensors=5 lr=0.001 weight_decay=0
BASELINE train_mean=2.333333 val_rmse=0.485913
FIRST_UPDATE epoch=1 batch=1 loss=0.514053 grad_norm=1.469859
EPOCH 01 train_l1=0.660116 train_mse=0.626989 train_total=0.643552 grad_norm=1.595439 val_pearson=-1.000000 val_rmse=0.301711 lr_next=[0,0,0,0] updates=3 seconds=22.99
CHECKPOINT /tmp/shl-fixed-smoke/last.pt
```

**Labeled and unlabeled inference**

```text
METRICS pearson=-1.000000 rmse=0.301711 l1=0.251444 mse=0.091030
PREDICTIONS rows=2 path=/tmp/shl-fixed-holdout.csv
METRICS unavailable: manifest has no true scores
PREDICTIONS rows=32 path=/tmp/shl-fixed-test.csv
```

The cold-cache and warm-cache smoke runs matched on split, metrics, and all 42 trainable tensors. The 32 unlabeled predictions matched the test manifest order exactly.

**60-second CPU benchmark**

On the 54/14 split, the first transcript pass took 4 min 21 s and an epoch with validation took 120.06 s. This timing run started before the final seed reset was added. The corrected cold- and warm-cache smoke runs verified reproducibility separately.

```text
BASELINE train_mean=2.898148 val_rmse=0.754916
EPOCH 01 train_l1=0.610128 train_mse=0.671986 train_total=0.641057 grad_norm=2.094481 val_pearson=0.510110 val_rmse=0.748721 lr_next=[0,0,0,0] updates=27 seconds=120.06
```

The smoke holdout has only two examples, so Pearson can be ±1 even when predictive quality is poor. Use the saved full validation split and its train-mean baseline to judge results.

### Prediction spread audit

The original full run's 32 test predictions ranged from 2.93556 to 2.95939. Its validation predictions had a standard deviation of 0.0052 against a target standard deviation of 0.7223. The original validation RMSE was 0.7707, compared with 0.7549 for the training-mean baseline. The checkpoint also predicted nearly constant scores on its training clips. Reloaded predictions reproduced the CSV, and swapping real inputs changed the raw logits by small amounts. An eight-clip memorization check with real recordings and the original learning rates reached RMSE 0.0041 with augmentation and dropout disabled. This checks the gradient path and does not estimate generalization.

The transcript audit found five training transcripts with 77–87% repeated four-grams. Retrying those five recordings reduced the fraction to 0–7%. There were no exact decoded audio duplicates among the 100 clips. The updated CPU sanity suite passed 11 checks, including the retry cache compatibility check.

Training now prints `VAL_SPREAD` alongside validation metrics, and inference prints `PREDICTION_SPREAD`. Watch both RMSE relative to the baseline and the output standard deviation when comparing runs.

| Same 14-clip holdout | RMSE | Pearson | Prediction standard deviation |
|---|---:|---:|---:|
| Original three-epoch run, best checkpoint | 0.7707 | 0.3401 | 0.0052 |
| Three-epoch rerun with the ASR retry, best checkpoint | 0.7627 | 0.4491 | 0.0070 |
| Training-mean baseline | 0.7549 | Undefined | 0.0000 |

The rerun used the same split, seed, 60-second cap, and optimizer settings, with zero data-loader workers for the audit. It exported all 32 test predictions in manifest order. The new test scores ranged from 2.91509 to 2.94160, with a standard deviation of 0.0063, so they remain compressed. On the 68 labeled clips, a separate ridge-regression diagnostic on frozen audio and text features achieved nested five-fold RMSE 0.7728 versus 0.7988 for the fold-specific training-mean predictor. This was a feature-signal check. The submitted architecture and its exports still use the multimodal scorer.

## Known limitations

- With 68 labels and no reliable speaker IDs, validation uses score bands when exact-score stratification is infeasible. It cannot guarantee speaker-disjoint partitions.
- Whisper can omit or regularize language that matters to the grammar rubric. An abbreviated audio window can miss errors later in the response.
- Short presets assess pipeline correctness. Their metrics do not establish model quality.
- The validation cache holds all frozen layers for every validation sample. It is disabled by default to limit memory use.
- The supplied test set has no labels. Use `--split validation` to demonstrate metric calculation.

