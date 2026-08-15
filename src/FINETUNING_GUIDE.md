# Fine-tuning guide

## Run

From the project root:

```powershell
.venv\Scripts\python.exe src\finetune_samid.py
```

Optional paths and settings are available through:

```powershell
.venv\Scripts\python.exe src\finetune_samid.py --help
```

## What the trainer does

- Uses 1-second waveform clips, matching the upstream SAMID training data.
- Holds out whole drone files instead of leaking overlapping windows.
- Uses a guarded time holdout only when a class has a single recording.
- Keeps the 86M-parameter AST backbone frozen.
- Caches 768-value AST embeddings and trains only the 3,074-parameter head.
- Caps the majority class and uses class-weighted, label-smoothed loss.
- Adds mild gain/shift/noise augmentation.
- Mixes real no-drone background into drone clips at varied SNRs.
- Uses the original head as a distillation teacher and parameter anchor.
- Rejects candidate epochs whose synthetic no-drone probe reaches 50%.
- Breaks accuracy ties in favor of the lower false-positive probe score.

The selected model is written to `models\samid-finetuned`. Details of the exact
split and selected epoch are written to `training_report.json` beside it.

## Current run

Seed 1337 selected epoch 25:

| Metric | Original head | Selected head |
|---|---:|---:|
| Held-out balanced accuracy | 63.0% | 100.0% |
| Drone recall | 26.0% | 100.0% |
| No-drone recall | 100.0% | 100.0% |
| Worst safety probe | 60.9% | 30.3% |

These numbers are useful diagnostics, not field accuracy. The drone holdout is
file-level, but the no-drone class has one recording and therefore only a time
holdout from the same session.

## Data that will improve the model most

Collect multiple independent sessions for both classes. A reasonable minimum is
five sessions per class across at least three locations; 15+ sessions per class
is much better.

Drone audio should vary by drone model, distance, altitude, direction, flight
behavior, weather, and microphone. No-drone audio should include the actual
deployment sites plus hard negatives such as lawnmowers, leaf blowers, aircraft,
traffic, insects, fans, wind, rain, and power tools.

Never split adjacent pieces of one original recording between training and
testing. The recording session—not the 1-second window—is the independent unit.

## Self-check

```powershell
.venv\Scripts\python.exe src\finetune_samid.py --selfcheck
```

This checks splitting and augmentation helpers without loading the model.
