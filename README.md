# DroneModel

GPU-based acoustic drone detection built around
`Rashidbm/samid-drone-detector` (Audio Spectrogram Transformer).

## Current model

The adapted checkpoint is in `models/samid-finetuned`. It was trained with a
frozen AST backbone, 1-second clips, real-background mixing, class balancing,
knowledge distillation, parameter anchoring, whole-file drone validation, and
an out-of-distribution safety gate.

The previous overfit checkpoint is preserved in
`models/samid-finetuned-overfit-backup`.

## Detect a drone

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py C:\path\to\recording.wav
```

The detector uses the upstream model's recommended inference recipe: 1-second
windows, 0.5-second hop, median smoothing, and three consecutive positive
windows. Run `--help` to see threshold and smoothing options.

## Interactive persistent CLI

To load the model once and analyze multiple files without repeating GPU startup:

```powershell
.venv\Scripts\python.exe src\drone_cli.py
```

Paste or drag an audio path into the terminal and press Enter. Enter `exit` to
unload the model, release GPU memory, and close the CLI. `Ctrl+C` and end-of-input
also trigger cleanup.

Enter `mic` to list microphone inputs and begin live classification. The CLI
analyzes a rolling 1-second window every 0.5 seconds. Press `Ctrl+C` while
listening to stop microphone mode and return to the `audio>` prompt; the model
stays loaded. You can also start a known device directly with `mic <index>`.

## Fine-tune again

Put audio in `Data\Drone` and `Data\NoDrone`, then run:

```powershell
.venv\Scripts\python.exe src\finetune_samid.py
```

The trainer writes the model and a machine-readable audit to
`models\samid-finetuned\training_report.json`.

## Compare models

```powershell
.venv\Scripts\python.exe src\test_samid.py
```

The default data is training-session data, so this command is a diagnostic and
memorisation check. For a real accuracy estimate, point `--data-dir` at audio
recorded on different days/locations and add `--independent`.

## Dataset references & attribution

For a complete breakdown of all integrated datasets, academic DOIs, open-source repository URLs, license types, and synthetic soundscape specifications, see [`DATASET_REFERENCES.md`](DATASET_REFERENCES.md).

