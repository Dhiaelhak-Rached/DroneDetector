# Evaluation baseline — `baseline-v1`

Frozen reference for every future model. Produced by Phase 0 of the
implementation plan. **Do not overwrite `models/baseline-v1`.**

Reproduce with:

```powershell
.venv\Scripts\python.exe src\evaluate.py --model models\baseline-v1
```

| | |
|---|---|
| Model | `models/baseline-v1` (copy of `models/samid-finetuned`, best epoch 25) |
| Manifest | `eval/manifest.csv`, 8 files, 5 sessions |
| Measured | 12 Aug 2026, RTX 3060 Laptop, torch 2.11.0+cu128 |
| Settings | 1.0 s window, 0.5 s hop, median 5, 3 consecutive, silence gate −55 dBFS |

## Headline numbers at threshold 0.50

| Metric | Value |
|---|---:|
| Window ROC AUC | 0.9889 |
| Drone files detected | 6 / 6 |
| Median time-to-detect | 1.0 s |
| Negative audio evaluated | **0.179 h** |
| False alarms observed | 0 |
| False alarms / hour | **0.00, 95% upper bound 16.8/h** |

## What these numbers do and do not say

**The false-alarm rate is the important line, and it is not zero.** Zero events
in 0.179 hours gives a 95% upper bound of 16.8 alarms per hour by the rule of
three. The honest statement is *"we cannot rule out an alarm every 3.6
minutes."* Demonstrating ≤1 alarm/hour requires **at least 3 hours** of negative
audio; we have eleven minutes.

**Almost nothing here is held out.** Cross-referencing `training_report.json`
against the manifest:

| File | Seconds | Status |
|---|---:|---|
| `Drone/2`, `Drone/3` | 220.0 | trained on |
| `Drone/1`, `Drone/4` | 50.7 | selected on (epoch 25 chosen using these) |
| `NoDrone/audio.wav` | 636.0 | trained *and* selected on (time split, same file) |
| `Drone/audiox.wav` | 12.0 | **unseen** |
| `Drone/Flying_Drone_Sound_Effect.wav` | 79.7 | **unseen** |
| `NoDrone/crunchy_chewing_sound_effect.wav` | 7.9 | **unseen** |

So `baseline-v1` has been tested against **1.5 minutes of unseen drone audio and
7.9 seconds of unseen negative audio.** The 6/6 detection rate rests almost
entirely on recordings the model was fitted to.

**The threshold sweep is suspiciously flat.** Detection and false alarms are
identical from 0.30 through 0.80 — the model is saturated, emitting near-0 or
near-1 with nothing in between. A model facing genuinely hard audio shows a real
trade-off curve. Flatness here means the test set contains nothing difficult,
not that the model is robust. It also means Phase 4 has no meaningful operating
point to choose yet.

**Two sessions collapse at 0.90.** Detection drops to 3/6, and median
time-to-detect jumps from 1.0 s to 43.5 s. That is the only visible sign of
margin in the whole sweep.

## Session inventory

| Session | Label | Files | Minutes | Alerts | Detected |
|---|---|---:|---:|---:|---:|
| `drone-audiotrimmer` | drone | 4 | 4.5 | 4 | 4/4 |
| `drone-audiox` | drone | 1 | 0.2 | 1 | 1/1 |
| `drone-stock-sfx` | drone | 1 | 1.3 | 1 | 1/1 |
| `nodrone-audio` | no_drone | 1 | 10.6 | 0 | 0/1 |
| `nodrone-stock-sfx` | no_drone | 1 | 0.1 | 0 | 0/1 |

### Session assignments are provisional

Assigned from filename provenance, not from knowledge of how the audio was
captured. **Verify before relying on any split.**

- `drone-audiotrimmer` — the four `N-[AudioTrimmer.com].wav` files are assumed
  to be one recording occasion, since AudioTrimmer is a trimming tool and the
  numbering suggests segments of a single source. If they are genuinely separate
  captures, split them and the dataset improves considerably. If they are one
  source, the current train/validation split leaks and epoch 25 was chosen on
  contaminated data.
- `drone-stock-sfx`, `nodrone-stock-sfx` — stock sound effects. Useful as
  distribution variety, but a library SFX is not a field recording and cannot
  stand in for deployment conditions.
- `drone-audiox` — provenance unknown; isolated as its own session because
  nothing proves it shares a source with anything else.

## Repository drift found during Phase 0

`MODEL_REPORT.md` describes 4 drone files (~4.5 min) and 1 no-drone file
(10.6 min). The working tree now holds **6 drone files and 2 no-drone files** —
`audiox.wav`, `Flying_Drone_Sound_Effect.wav`, and
`crunchy_chewing_sound_effect.wav` were added after training.

Consequence: re-running `src/finetune_samid.py` today would not reproduce
`baseline-v1`. With two files in `NoDrone/`, the trainer takes its
whole-file-holdout branch instead of the single-file time-split branch that
actually produced this model. The manifest and `models/baseline-v1` now pin
both, so this cannot happen silently again.

## What Phase 0 changed

Nothing about the model. `baseline-v1` is byte-identical to
`models/samid-finetuned`, and TF32 was deliberately left off so these numbers
reflect current production settings exactly.

## Gate for later phases

- **Phase 1 (speed)** — these numbers must hold within noise after each of
  TF32, length truncation, and fp16. ROC AUC is the sensitive tracker; the
  event-level metrics are too saturated to detect a regression.
- **Phase 3 (retrain)** — a new head must beat this on false alarms per hour
  *and* detection rate, measured on a session quarantined from training.
  Beating 6/6 on these files is not evidence of anything.

---

# Phase 1 verification — passed 12 Aug 2026

Inference is now TF32 + fp16 + 128 spectrogram frames + batch 32. The weights
are untouched; only how they are executed changed. Every configuration below
was scored against the same manifest with the same `baseline-v1` weights.

| Configuration | ROC AUC | Detected | False alarms | Median TTD |
|---|---:|---:|---:|---:|
| fp32, 1024 frames | 0.9889 | 6/6 | 0 | 1.0 s |
| fp32, 128 frames | 0.9889 | 6/6 | 0 | 1.0 s |
| **fp16, 128 frames** | **0.9889** | **6/6** | **0** | **1.0 s** |

Metrics are identical, not merely close.

## Speed, attributed per step

Measured over 281 real windows, scoring only:

| Step | ms / window | Gain |
|---|---:|---:|
| Before — no TF32, fp32, 1024 frames, batch 8 | 138.72 | — |
| + TF32 | 72.72 | 1.9× |
| + batch 32 | 78.36 | 0.9× |
| + 128 frames | 6.94 | 11.3× |
| + fp16 | **4.40** | 1.6× |
| **End to end** | | **31.5×** |

Full-manifest evaluation went from 149.3 s to 11.8 s — 5.9 ms/window including
file I/O and resampling, or **86× realtime**.

Note that batch 32 is a slight *loss* at 1024 frames (VRAM pressure with 1214
tokens) and a win only once the sequence is trimmed. The two changes are
coupled; do not adopt the batch size alone.

## Where the score drift actually comes from

Truncation moves individual window scores materially; fp16 does not.

| Change | max abs delta | mean abs delta | Threshold flips |
|---|---:|---:|---:|
| 128 frames vs 1024 (fp32) | 0.2552 | 0.0473 | 0 / 281 |
| fp16 vs fp32 (both 128) | 0.00114 | 0.000188 | 0 / 281 |

**A 0.26 maximum shift is not negligible, and zero flips here is partly luck.**
It holds because this test set is saturated — scores sit near 0 or near 1, so a
0.26 shift rarely crosses 0.5. On genuinely hard audio, windows sitting near the
threshold could flip. **Re-run this comparison once Phase 2 data exists**; if
flips appear, `--frames 1024` restores the original behaviour at roughly a
quarter of the speed, and retraining the head on 128-frame embeddings (minutes,
since the trainer already caches them) should recover it at full speed.

fp16 at 1.1e-03 is far below any decision boundary and can be considered free.

## Step deliberately skipped

The plan's step 5 — computing the mel filterbank once per file instead of once
per overlapping window — was **verified correct but not implemented.** Slicing a
whole-file fbank matches per-window extraction to 9.5e-07 (float32 noise), and
frame alignment is exact because a 0.5 s hop is exactly 50 frames.

It was skipped because it no longer pays. Feature extraction is ~2.0 ms of the
4.40 ms budget and the overlap saving is at most half of that: ~17% overall, on
a path already running at 86× realtime, in exchange for bypassing the extractor
API and hand-reimplementing its normalization. The microphone path gains
nothing — 2 ms against a 500 ms hop budget.

Revisit if inference moves to CPU or to a device without a GPU, where feature
extraction becomes a much larger share of the budget.

## Reproduce

```powershell
.venv\Scripts\python.exe src\evaluate.py --model models\baseline-v1
.venv\Scripts\python.exe src\evaluate.py --model models\baseline-v1 --fp32 --frames 1024
```
