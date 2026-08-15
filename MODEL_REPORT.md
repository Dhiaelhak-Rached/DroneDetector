# Drone Detection Model Report

## 1. Project overview

This project uses an Audio Spectrogram Transformer (AST) to detect whether an
audio recording contains a drone. The detector has two output classes:

```text
0 = no_drone
1 = drone
```

The active fine-tuned model is stored in:

```text
models\samid-finetuned
```

The previous overfit checkpoint is preserved in:

```text
models\samid-finetuned-overfit-backup
```

## 2. Pretrained models

The project started with this pretrained drone detector:

```text
Rashidbm/samid-drone-detector
```

Its underlying backbone was originally based on:

```text
MIT/ast-finetuned-audioset-10-10-0.4593
```

The model lineage is therefore:

```text
MIT AudioSet AST
        ↓
Rashidbm SAMID drone detector
        ↓
Our locally fine-tuned drone detector
```

AST means **Audio Spectrogram Transformer**. Instead of reading raw audio
directly, it analyzes a time-frequency representation of the sound.

## 3. Model architecture

Important model properties:

| Property | Value |
|---|---:|
| Input sample rate | 16,000 Hz |
| Audio channels | Mono |
| Training clip duration | 1 second |
| Mel-frequency bands | 128 |
| Maximum spectrogram frames | 1,024 |
| Transformer layers | 12 |
| Hidden representation size | 768 |
| Output classes | 2 |
| Total parameters | Approximately 86.2 million |

The processing pipeline is:

```text
Audio waveform
    ↓
128-band mel spectrogram
    ↓
Spectrogram patches
    ↓
12-layer AST backbone
    ↓
768-dimensional embedding
    ↓
Classification head
    ↓
drone / no_drone
```

## 4. What the 768 features represent

The 768 features are learned internal values produced by the AST. They are not
manually named measurements where one feature always means volume and another
always means rotor frequency.

Together, the representation can encode information such as:

- Dominant sound frequencies
- Rotor harmonics and their spacing
- Repeating blade-pass patterns
- Frequency modulation
- Temporal changes
- Tonal versus broadband sounds
- Background acoustic texture
- Relationships between different frequency regions
- Similarity to sounds learned during pretraining

The representation is distributed. One drone characteristic can affect many
dimensions, and one dimension can contribute to several acoustic concepts.

## 5. Parameter counts

The complete model contains approximately **86,190,338 parameters**.

| Component | Parameters | Fine-tuned? |
|---|---:|---|
| AST backbone | Approximately 86,187,264 | No, frozen |
| Classification head | 3,074 | Yes |
| Complete model | Approximately 86,190,338 | Partially |

Only approximately **0.0036%** of the model parameters were updated. Integrity
verification confirmed that exactly four tensors changed:

```text
classifier.layernorm.weight
classifier.layernorm.bias
classifier.dense.weight
classifier.dense.bias
```

Every AST backbone tensor remained identical to the pretrained model.

## 6. Fine-tuning data

The available dataset contains:

- Four drone recordings, totaling approximately 4.5 minutes
- One no-drone recording, approximately 10.6 minutes long

All recordings were converted to mono, resampled to 16 kHz, and divided into
1-second clips.

### Drone split

```text
Training:   files 2 and 3
Validation: files 1 and 4
```

Whole drone files were held out so overlapping windows from the same file could
not appear in both training and validation.

### No-drone split

Only one no-drone recording was available. Approximately the first 80% was used
for training and the last 20% for validation. A one-second guard region was
placed between them to prevent overlapping windows.

The resulting training run used:

| Split | Windows |
|---|---:|
| Training | 1,107 |
| Validation | 176 |
| Training drone windows | 436 |
| Training no-drone windows | 671 |

## 7. How the model was fine-tuned

We used frozen-backbone transfer learning:

1. Each 1-second clip was converted into a mel spectrogram.
2. The frozen AST converted the clip into a 768-dimensional embedding.
3. The embeddings were cached to avoid repeatedly running the large backbone.
4. Only the final 3,074-parameter classification head was trained.
5. The prediction was compared with the correct `drone` or `no_drone` label.
6. The classification-head weights were updated to reduce the training loss.

The command used for training was:

```powershell
.venv\Scripts\python.exe src\finetune_samid.py
```

### Data augmentation

The training pipeline used:

- Random volume changes
- Random time shifts
- Low-level noise
- Real no-drone background mixed into drone clips
- Different signal-to-noise ratios
- Synthetic silence, noise, tones, and frequency sweeps as no-drone guards

### Training protections

The optimization process included:

- Class-weighted cross-entropy
- Label smoothing
- Knowledge distillation from the original classifier
- Parameter anchoring toward the original classifier
- Gradient clipping
- AdamW optimizer
- Learning rate of `0.0001`
- Cosine learning-rate schedule
- Fixed random seed `1337`
- Maximum of 30 epochs

After each epoch, the model was evaluated on held-out audio and synthetic
non-drone sounds. A candidate checkpoint was rejected if a safety probe reached
the normal 50% drone threshold. When accuracy was tied, the checkpoint with the
lower safety-probe score was preferred.

Epoch **25** was selected.

## 8. Accuracy results

### Held-out training validation

| Metric | Original head | Selected head |
|---|---:|---:|
| Balanced accuracy | 63.0% | **100.0%** |
| Drone recall | 26.0% | **100.0%** |
| No-drone recall | 100.0% | **100.0%** |
| Worst safety-probe score | 60.9% | **30.3%** |

### End-to-end diagnostic comparison

The original and fine-tuned models were also evaluated on identical 1-second
windows with a 0.5-second hop and production smoothing:

| Metric | Original model | New fine-tuned model |
|---|---:|---:|
| Balanced accuracy | 70.5% | **100.0%** |
| Drone recall | 41.0% | **100.0%** |
| No-drone specificity | 100.0% | **100.0%** |
| Drone precision | 100.0% | **100.0%** |
| Drone windows detected | 221 / 539 | **539 / 539** |
| False-positive windows | 0 / 1,272 | **0 / 1,272** |

The previous fine-tuned model assigned approximately 72% drone confidence to a
pure 440 Hz tone. The new model reduced this to approximately 18%. In the
separate end-to-end comparison, all five silence, noise, tone, and chirp probes
remained below the 50% threshold.

## 9. Accuracy and overfitting warning

The reported **100% is diagnostic accuracy on the available recordings. It is
not confirmed real-world accuracy.**

There is still a significant risk of session-specific overfitting because:

- The four drone files may come from the same recording session.
- There is only one no-drone recording.
- No-drone training and validation segments come from that same recording.
- The same microphones, environments, or recording conditions may create
  shortcuts that do not generalize.

The new model is less obviously overfit than the previous checkpoint because it
uses stricter splitting, conservative training, augmentation, anchoring, and
safety probes. However, synthetic probes cannot replace independent field data.

The correct conclusion is:

> The new model is promising and substantially safer on current diagnostics,
> but its real-world accuracy remains unknown until it is evaluated on new
> recording sessions.

## 10. Testing a new file

From the project directory, run:

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py "C:\path\to\new-recording.wav"
```

The detector automatically uses:

```text
models\samid-finetuned
```

The model can also be selected explicitly:

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py "C:\path\to\audio.wav" --model "models\samid-finetuned"
```

Keep the default threshold of `0.5` initially. Lowering it increases sensitivity
but may also increase false alarms.

### Persistent interactive CLI

For repeated testing without loading the model before every file:

```powershell
.venv\Scripts\python.exe src\drone_cli.py
```

The CLI loads the model into GPU memory once, accepts audio paths until `exit` is
entered, and releases the model and cached GPU memory when it closes. It also
handles `Ctrl+C` and end-of-input cleanup.

Enter `mic` inside the same CLI to select an input device and start live
classification. Microphone audio is processed as a rolling 1-second window with
a 0.5-second hop and causal median smoothing. Three consecutive positive scores
produce a drone alert. Pressing `Ctrl+C` stops only microphone monitoring and
returns to file mode while keeping the model loaded.

## 11. Testing independent labeled data

Create a separate dataset that was never used for training:

```text
NewTestData/
  Drone/
    drone-session-1.wav
  NoDrone/
    background-session-1.wav
```

Then run:

```powershell
.venv\Scripts\python.exe src\test_samid.py --data-dir "C:\path\to\NewTestData" --independent
```

For a trustworthy evaluation, record on different days and in different
locations. Include different drone models, distances, microphones, wind,
traffic, aircraft, insects, fans, lawnmowers, and power tools.

Do not fine-tune on the new test files before measuring performance.

## 12. Real-time readiness

The interactive CLI now supports near-real-time microphone detection in addition
to completed audio files.

Current inference uses:

- 1-second windows
- A new prediction every 0.5 seconds
- Median smoothing across five scores
- Three consecutive positive windows before declaring a drone
- Near-silence rejection below -55 dBFS

The approximate minimum algorithmic detection delay is around two seconds. The
CLI implements continuous capture, a rolling buffer, causal smoothing, and alert
reset logic. It is a near-real-time monitoring tool rather than a hard real-time
system; deployment still requires latency and long-duration reliability testing
on the intended microphone and computer.
