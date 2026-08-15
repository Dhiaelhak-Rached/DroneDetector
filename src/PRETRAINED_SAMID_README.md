# Detector guide

## Run

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py C:\path\to\audio.wav
```

If `models\samid-finetuned` exists, it is used by default. Select the original
model explicitly with:

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py C:\path\to\audio.wav --model Rashidbm/samid-drone-detector
```

## Inference behavior

Audio is converted to mono and resampled to 16 kHz. The detector then uses:

- 1.0-second windows;
- 0.5-second hop;
- median filtering over five scores;
- three consecutive scores at or above 0.5;
- rejection of near-silent windows below -55 dBFS.

This matches the upstream model's recommended long-audio approach and avoids
diluting a brief fly-past into one file-wide mean.

Each detected event is printed with its start, end, and peak score.

## Useful options

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py --help
```

- `--threshold`: lower for more sensitivity, raise for fewer false alarms.
- `--consecutive`: number of consecutive positive windows required.
- `--median-kernel`: temporal smoothing width; odd values are clearest.
- `--batch-size`: lower this if GPU memory is insufficient.
- `--silence-dbfs`: near-silence rejection level.

Do not tune these on the final test set. Choose them on independent validation
recordings from the intended environment.

## Self-check

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py --selfcheck
```

The detector is CUDA-only. If CUDA is unavailable, make sure you are using the
project's `.venv` Python rather than a system Python installation.
