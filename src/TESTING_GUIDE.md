# Testing guide

## Compare original and adapted models

```powershell
.venv\Scripts\python.exe src\test_samid.py
```

The evaluator gives both models identical 1-second windows with a 0.5-second
hop, applies production median smoothing, and reports:

- balanced accuracy;
- drone recall and no-drone specificity;
- precision and confusion counts;
- per-file event decisions;
- synthetic silence, noise, tone, and chirp probes.

## Current diagnostic result

On the five provided files:

| Model | Balanced accuracy | Recall | Specificity | Precision |
|---|---:|---:|---:|---:|
| Original | 70.5% | 41.0% | 100.0% | 100.0% |
| Adapted | 100.0% | 100.0% | 100.0% | 100.0% |

The adapted model caught 539/539 drone windows and produced 0/1,272 false
positive no-drone windows. All five OOD probes stayed below 25% in the separate
end-to-end test (the training safety suite uses additional probes and reported a
30.3% worst case).

This is not an unbiased field score: all files come from the available training
sessions. The trainer did hold out drone files, but the only no-drone file must
appear on both sides of a guarded time split.

## Test real unseen sessions

Create this layout somewhere outside the training data:

```text
TestData/
  Drone/
    new-drone-session-1.wav
  NoDrone/
    new-background-session-1.wav
```

Then run:

```powershell
.venv\Scripts\python.exe src\test_samid.py --data-dir C:\path\to\TestData --independent
```

Only use `--independent` when none of the source recordings contributed audio to
training. Use balanced accuracy rather than ordinary accuracy when class sizes
differ.

## Threshold tuning

```powershell
.venv\Scripts\python.exe src\test_samid.py --data-dir C:\path\to\TestData --independent --threshold 0.45
```

Lower thresholds usually increase recall and false alarms. Higher thresholds
usually reduce both. Choose the threshold on an independent validation set, then
report final performance once on a separate test set.
