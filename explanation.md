# DroneModel: Complete Technical Explanation

This document explains the current DroneModel project as it exists in the
repository. It describes the model architecture, audio preprocessing, file and
microphone inference, fine-tuning, dataset splitting, evaluation, checkpoint
selection, and the interactive retraining workflow.

This is a description of the current implementation. Where the implementation
has limitations or where two execution paths behave differently, those details
are stated explicitly rather than hidden.

## 1. What the project does

DroneModel is a binary acoustic classifier. It listens to audio and predicts
one of two classes:

```text
0 = no_drone
1 = drone
```

The detector is based on an Audio Spectrogram Transformer (AST). It does not
process an entire long recording as one classification. Instead, it repeatedly
classifies short one-second windows, smooths the sequence of scores, and
requires several consecutive positive windows before declaring a drone event.

The main processing path is:

```text
Audio file or microphone
        |
        v
Convert to mono and 16 kHz
        |
        v
Split into 1-second windows every 0.5 seconds
        |
        v
Reject near-silent windows
        |
        v
Convert each window into a normalized log-mel spectrogram
        |
        v
AST transformer produces a 768-value audio embedding
        |
        v
Classification head produces no_drone and drone logits
        |
        v
Softmax converts logits into class scores
        |
        v
Smooth drone scores and require consecutive positives
        |
        v
NO DRONE or DRONE ALERT
```

## 2. Important project files

The core files are:

| Path | Responsibility |
|---|---|
| `src/pretrained_samid_detector.py` | Shared model loading, preprocessing, scoring, smoothing, and one-file inference |
| `src/drone_cli.py` | Persistent interactive interface, file analysis, live microphone detection, alert capture, retraining, comparison, and promotion |
| `src/finetune_samid.py` | Dataset loading, session splitting, augmentation, embedding extraction, head training, model selection, and checkpoint saving |
| `src/evaluate.py` | Manifest creation, session grouping, model scoring, ROC AUC, false-alarm metrics, detection rate, and threshold sweep |
| `src/test_samid.py` | Simpler diagnostic comparison of models on labeled folders and synthetic probes |
| `eval/manifest.csv` | File paths, labels, session IDs, durations, and SHA-256 hashes |
| `models/samid-finetuned/` | Active local model used by default |
| `models/baseline-v1/` | Frozen historical baseline used for candidate comparison |
| `models/candidates/` | Timestamped checkpoints created by interactive retraining |
| `captures/` | Six-second microphone clips automatically saved when a live alert starts |
| `Data/Drone/` | Files treated as positive drone examples |
| `Data/NoDrone/` | Files treated as negative no-drone examples |

## 3. Model lineage

The original model lineage is:

```text
MIT AudioSet AST
        |
        v
Rashidbm/samid-drone-detector
        |
        v
Local DroneModel fine-tuned checkpoint
```

The upstream Hugging Face checkpoint used by the standalone trainer is:

```text
Rashidbm/samid-drone-detector
```

The current active model is normally loaded from:

```text
models/samid-finetuned
```

If that directory does not exist, the inference code falls back to the upstream
Hugging Face model.

When fine-tuning is launched directly with `src/finetune_samid.py`, the default
starting checkpoint is the upstream model. When fine-tuning is launched with
the interactive CLI's `train` command, the default starting checkpoint is the
currently active local model unless `--base-model` is supplied.

## 4. AST architecture

AST means Audio Spectrogram Transformer. It applies the transformer idea used
in vision models to an audio spectrogram.

The active model configuration contains:

| Property | Current value |
|---|---:|
| Input sample rate | 16,000 Hz |
| Input channels | Mono |
| Classes | 2 |
| Mel-frequency bins | 128 |
| Current maximum spectrogram frames | 128 |
| Patch size | 16 x 16 |
| Frequency patch stride | 10 |
| Time patch stride | 10 |
| Transformer layers | 12 |
| Attention heads per layer | 12 |
| Hidden size | 768 |
| Transformer intermediate size | 3,072 |
| Output labels | `no_drone`, `drone` |

### 4.1 Spectrogram features

The Hugging Face `ASTFeatureExtractor` converts a waveform into normalized
log-mel filter-bank features. The active preprocessor uses:

```text
sampling_rate = 16000
num_mel_bins  = 128
max_length    = 128
mean          = -4.2677393
std           = 4.5689974
do_normalize  = true
```

Conceptually, one feature value describes the energy in one frequency band at
one short moment in time. The complete feature matrix describes how the
frequency content changes during the one-second window.

### 4.2 Spectrogram patches

AST divides the spectrogram into overlapping 16-by-16 patches. With 128 mel
bins, 128 time frames, and stride 10, the current model has:

```text
frequency patches = (128 - 16) / 10 + 1 = 12
time patches      = (128 - 16) / 10 + 1 = 12
audio patches     = 12 x 12 = 144
```

AST also uses a classification token and a distillation token, producing:

```text
144 audio tokens + 2 special tokens = 146 transformer tokens
```

Each token is represented by 768 learned values.

### 4.3 Transformer backbone

The 146 tokens pass through 12 transformer layers. Self-attention allows each
time-frequency patch to interact with all other patches. This enables the
network to represent patterns such as:

- Repeating blade-pass harmonics
- Relationships between a fundamental frequency and its harmonics
- Frequency modulation caused by changing rotor speed
- Tonal motor noise versus broadband wind noise
- Temporal changes in the spectrum
- Background acoustic texture
- Similarities to sound classes learned during AudioSet pretraining

The features are distributed learned representations. There is not one named
internal value for RPM, one for distance, and one for loudness. Many hidden
values jointly represent each acoustic property.

### 4.4 Pooling and classification head

The AST backbone produces a pooled 768-value representation for each audio
window. The classification head contains:

1. A layer-normalization operation over the 768 values.
2. A dense layer mapping 768 values to two logits.

The head contains 3,074 trainable parameters:

```text
LayerNorm scale and bias: 768 + 768             = 1,536
Dense weights and bias:   (768 x 2) + 2         = 1,538
Total:                                           3,074
```

The two output logits are arbitrary real numbers. Softmax converts them into
two values that sum to one:

```text
P(no_drone) + P(drone) = 1
```

The project calls the `P(drone)` output the drone score. Although it is printed
as a percentage, it should be understood as a model score unless it has been
calibrated on independent data.

## 5. Why the model uses 128 frames instead of 1,024

The upstream checkpoint was configured for 1,024 spectrogram frames, roughly a
10.24-second input. This project classifies one-second windows, which occupy
about 98 real feature frames. Keeping a 1,024-frame transformer sequence would
therefore spend most computation on padding.

At 1,024 frames, AST has 101 time patches:

```text
12 frequency patches x 101 time patches + 2 tokens = 1,214 tokens
```

At 128 frames, it has only 146 tokens. This dramatically reduces the cost of
self-attention.

The `trim_frames` function changes the positional embedding table and the model
configuration. Because AST flattens patches in frequency-major order, it cannot
take one contiguous slice of the old position embeddings. It keeps the first
12 time positions inside every frequency row, plus the two special tokens.

The saved active model already declares `max_length = 128`. The trimming
function is still able to adapt a longer upstream checkpoint when it is loaded
for training or inference.

## 6. Model loading and GPU execution

The project intentionally requires a CUDA-capable PyTorch installation for the
main training and inference paths.

During inference:

1. The feature extractor and model are loaded from the selected checkpoint.
2. Positional embeddings are trimmed if the requested frame count is shorter
   than the checkpoint configuration.
3. The model is moved to the CUDA GPU.
4. It is cast to FP16 by default and placed in evaluation mode.
5. TF32 matrix multiplication is enabled for compatible NVIDIA GPUs.

The default inference batch size is 32 windows. `--fp32` disables FP16 model
execution. The model is never updated during inference because scoring runs
inside PyTorch inference mode.

## 7. Audio loading and normalization

File audio is read with `soundfile` as floating-point samples.

### 7.1 Channel conversion

Audio is always loaded as a two-dimensional array and averaged across channels:

```text
mono[t] = mean of all channels at sample t
```

This means stereo spatial information is discarded.

### 7.2 Resampling

If the source rate is not 16 kHz, the waveform is converted with polyphase
resampling from SciPy. The conversion ratio is represented as a bounded
fraction before calling `resample_poly`.

### 7.3 Input validation

The loader rejects a waveform containing NaN or infinite values.

### 7.4 Amplitude handling

There is no global loudness normalization applied to every waveform before
inference. The AST feature extractor performs its configured spectrogram
normalization, but raw waveform level still matters to the silence gate and can
affect the spectrogram.

## 8. Sliding-window file inference

The default detector settings are:

```text
window duration       = 1.0 second
window hop            = 0.5 second
drone threshold       = 0.50
median kernel         = 5 scores
required positives    = 3 consecutive scores
silence threshold     = -55 dBFS
batch size            = 32
spectrogram frames    = 128
```

A long file is divided into overlapping windows. For example:

```text
window 0: 0.0 s to 1.0 s
window 1: 0.5 s to 1.5 s
window 2: 1.0 s to 2.0 s
window 3: 1.5 s to 2.5 s
...
```

If at least half a window remains at the end, the detector retains that tail
and lets the feature extractor pad it. If the entire file is one second or
shorter, it becomes one padded window.

### 8.1 Silence gate

Before sending a window through AST, the project calculates its RMS level and
converts it to dBFS:

```text
RMS  = sqrt(mean(samples^2))
dBFS = 20 * log10(RMS)
```

If the level is below -55 dBFS, the model is not run for that window and its
drone score is set directly to `0.0`. This saves computation and prevents model
padding behavior from creating a nonzero classification score for digital
silence.

### 8.2 Per-window scoring

Audible windows are processed in batches:

1. Convert waveforms to AST input features.
2. Move features to the GPU using the model's data type.
3. Run the AST classifier.
4. Apply softmax to the two logits.
5. Extract the score belonging to the `drone` label.

The result for a file is a chronological list such as:

```text
[0.04, 0.08, 0.72, 0.81, 0.76, 0.20, ...]
```

### 8.3 Offline smoothing

File inference applies a SciPy median filter with kernel size 5. For each
position it replaces the score with a local median. This suppresses isolated
high or low scores.

Important: this offline median filter is centered. Except at boundaries, it can
use scores from both before and after the current position. It is therefore not
the same as the causal rolling median used in microphone mode.

### 8.4 Event decision

After smoothing, every score at or above 0.5 is positive. Adjacent positive
scores are grouped into runs. A normal file must contain at least three
consecutive positive scores for the run to be accepted as a drone event.

For very short files, the standalone file detector uses:

```text
required = min(3, number of available windows)
```

Therefore a one-window file can be classified as a drone from one positive
window. This differs from event evaluation, which excludes files that cannot
produce the full required number of windows.

## 9. Live microphone inference

The interactive CLI loads the model once and keeps it in GPU memory. Entering
`mic` lists available input devices and starts continuous monitoring.

### 9.1 Capture rate

The CLI first tries to open the microphone directly at 16 kHz. If the device
does not support that rate, it uses the device's native rate and resamples each
one-second model window to 16 kHz.

### 9.2 Streaming buffer

The microphone callback receives approximately 0.1-second blocks. It converts
each block to mono and puts it into a queue with a maximum size of 64 blocks.
The callback avoids model inference and terminal output so that it can return
quickly. Full queues and audio-device status conditions increment a dropped
block counter.

The main loop concatenates blocks into a rolling waveform buffer. Whenever at
least one second is available, it:

1. Takes the oldest one-second window.
2. Advances the buffer by 0.5 seconds.
3. Resamples the window if required.
4. Scores it with the same AST inference function.
5. Appends the raw score to recent score history.

### 9.3 Causal smoothing and alert state

Live mode stores up to the latest five scores and calculates their median. It
does not have access to future audio, so this is causal smoothing.

If the rolling median is at least the threshold, a consecutive-positive
counter increases. Otherwise the counter resets to zero. When it reaches three,
an alert begins. The code separately tracks whether an alert is already active,
so it prints one start notification rather than creating a new alert on every
positive window. When the score becomes negative, the alert ends.

With a one-second window, 0.5-second hop, median history, and three consecutive
positives, the practical alert delay is greater than the duration of a single
window. Startup history and smoothing can add further delay.

### 9.4 Automatic alert capture

Live mode continuously keeps about six seconds of recent raw microphone blocks.
When a new alert begins, those blocks are saved to `captures/` with a filename
containing the timestamp and smoothed trigger score:

```text
YYYYMMDD-HHMMSS_score.wav
```

For example, `_083.wav` means the recorded trigger score rounded to 83 percent.
These clips are intended for human review. The current workflow tells the user
to move confirmed no-drone alerts into `Data/NoDrone/` before retraining.

## 10. Dataset organization

The trainer treats folder placement as the label:

```text
Data/
  Drone/      -> label 1, drone
  NoDrone/    -> label 0, no_drone
```

Supported formats are WAV, FLAC, OGG, AIFF, and AIF. MP3 is not supported by
the current command-line validation.

The code assumes that every complete training window taken from a file inherits
the label of its folder. It does not use time-stamped annotations inside a long
recording.

## 11. Evaluation manifest

`eval/manifest.csv` is the dataset inventory. Its columns are:

| Column | Meaning |
|---|---|
| `path` | Project-relative audio path |
| `label` | `drone` or `no_drone` |
| `session_id` | Recording occasion or source group |
| `seconds` | Audio duration rounded to one decimal place |
| `sha256` | SHA-256 hash of the complete file |

Running evaluation with `--scan`, or using the CLI's `train` command, scans the
`Data` tree and rebuilds the manifest. Existing manually assigned session IDs
are preserved unless they end in `-unassigned`.

Session IDs are inferred from known filename conventions:

- ESC-style files are grouped by the original FreeSound clip ID.
- Bebop and Membo dataset segments are grouped by their capture name after
  removing the segment counter.
- `extra_membo` files are grouped by their D-number prefix.
- Live captures are grouped by date.
- Unknown filename patterns receive `drone-unassigned` or
  `no_drone-unassigned`.

The scanner calculates file hashes and reports files whose contents changed
since the previous scan. The hash is stored for auditing, but the current
training and evaluation functions do not automatically remove duplicate hashes.

## 12. Fine-tuning overview

Fine-tuning is deliberately conservative. It freezes the complete AST backbone
and trains only the 3,074-parameter classification head.

The high-level workflow is:

```text
Load starting checkpoint
        |
        v
Trim model and extractor to 128 frames
        |
        v
Load and split drone/no-drone audio by session
        |
        v
Balance classes and create augmented examples
        |
        v
Generate synthetic negative guards and probes
        |
        v
Run frozen AST once and cache all 768-value embeddings
        |
        v
Train only the classifier head on cached embeddings
        |
        v
Evaluate every epoch on validation embeddings and safety probes
        |
        v
Restore the best eligible head
        |
        v
Save model, feature extractor, configuration, and training report
```

## 13. Fine-tuning audio windows

Training audio is converted to mono and resampled to 16 kHz in the same general
way as inference audio.

Training and validation use:

```text
clip size = 1.0 second
hop       = 1.0 second
```

Therefore the normal training windows do not overlap. Unlike file inference,
the training `sliding_windows` function returns only complete windows. A file
shorter than one second produces no training window and is not padded by this
function.

## 14. Train/validation splitting

Drone and no-drone folders are split independently.

### 14.1 Session-aware branch

If a class contains at least two session groups, the trainer holds out complete
sessions until their combined duration is near 20 percent of the class duration.
No file from a held-out session is used to make training windows.

For 12 or fewer groups, the chooser examines every nonempty proper subset and
selects the subset whose total duration is closest to the 20-percent target.

For more than 12 groups, it sorts groups by descending duration and greedily
adds the longest groups until it reaches the target. It prevents the validation
set from consuming every group.

### 14.2 Single-session fallback

If a class has only one session, an independent session holdout is impossible.
The trainer splits that recording by time:

- Earlier approximately 80 percent for training
- Later approximately 20 percent for validation
- A half-window gap on each side of the cut, producing a one-second guard zone

This avoids direct overlap around the boundary but does not make the validation
audio an independent recording occasion.

### 14.3 Validation-size warning

The trainer warns when either class has fewer than 30 validation windows. It
stops if either class lacks at least one training window or at least one
validation window.

## 15. Class balancing

Before augmentation, the project limits how many negative windows can be used:

```text
maximum no_drone windows = 1.5 x number of drone windows
```

If there are more negative windows, it randomly samples the allowed number
without replacement using the configured random seed.

This is window-level balancing. The current code does not give every session
equal weight; a session containing many windows can contribute more training
examples than a short session.

The final loss also uses inverse-frequency class weights calculated from the
complete augmented training labels.

## 16. Training augmentation

Each retained real training window remains in the dataset. The trainer also
creates one augmented copy of every retained drone window and every retained
no-drone window.

### 16.1 Augmentation applied to every copy

Each augmented copy receives:

1. Random gain from -6 dB to +6 dB.
2. A random circular time shift using `numpy.roll`.
3. Peak limiting to 0.99 if the result would exceed that magnitude.

### 16.2 Drone background mixing

Every augmented drone copy is mixed with a randomly selected real no-drone
training window. The target signal-to-noise ratio is chosen uniformly from
3 dB to 18 dB.

Given signal RMS `S`, noise RMS `N`, and desired SNR `R`, the noise scaling is
approximately:

```text
scale = S / (N * 10^(R/20))
mixed = signal + scale * noise
```

This teaches the head to recognize drone evidence when real negative background
audio is also present.

### 16.3 No-drone noise augmentation

An augmented no-drone copy has a 50-percent chance of being mixed with white
noise at an SNR between 20 dB and 35 dB.

### 16.4 Synthetic negative training guards

The trainer adds definitely negative synthetic examples:

- Digital silence
- Pure tones at 120, 260, 510, 1,030, and 2,100 Hz
- Eight white-noise clips at different amplitudes
- Frequency sweeps from 80 to 3,000 Hz, 3,000 to 80 Hz, and 300 to 1,200 Hz

These are included as `no_drone` training examples.

## 17. Frozen embedding extraction

All AST backbone parameters have `requires_grad = False`. Before head training,
the project passes all training, validation, and safety-probe waveforms through
the frozen backbone.

For each one-second clip:

```text
waveform -> AST feature extractor -> frozen AST -> 768-value pooler output
```

The resulting embedding tensors are moved to CPU and cached in memory. The
large AST is therefore evaluated only once per augmented waveform, not once per
epoch.

After embeddings are created, waveform lists and GPU cache references are
released. The small classifier is then trained on CPU.

This design makes head training fast, but it also means augmentation is fixed
before training. Each example has one generated augmented copy; a fresh
augmentation is not created every epoch.

## 18. Fine-tuning loss function

The head is trained with three objectives.

### 18.1 Supervised classification loss

The main objective is class-weighted cross-entropy with label smoothing 0.05.
Class weights are computed as:

```text
weight[class] = total examples / (2 x examples in class)
```

Label smoothing prevents the supervised target from being an exact probability
of one for the correct class and zero for the other class.

### 18.2 Knowledge distillation

Before any update, the starting classifier scores every training embedding.
Those logits become the teacher targets. During training, the new head is
encouraged to preserve the starting head's output distribution.

The implementation uses KL divergence with temperature 2. Multiplication by
`temperature^2`, which is 4, preserves the expected gradient scale.

### 18.3 Parameter anchoring

The initial classifier parameters are copied before training. An anchor penalty
calculates the mean squared change between every current classifier parameter
and its starting value.

### 18.4 Combined objective

The complete loss is:

```text
loss = 0.75 x supervised_cross_entropy
     + 0.25 x distillation_KL
     + 0.10 x parameter_anchor_penalty
```

The weights are regularization choices; the three individual terms are not
necessarily on identical numeric scales.

## 19. Head optimizer and training loop

The current defaults are:

| Setting | Value |
|---|---:|
| Maximum epochs | 30 |
| Embedding batch size on GPU | 8 |
| Classifier batch size on CPU | 64 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.001 |
| Label smoothing | 0.05 |
| Gradient clipping | 1.0 |
| Scheduler | Cosine annealing |
| Early-stopping patience | 8 eligible epochs |
| Random seed | 1337 |

For each classifier batch, the trainer:

1. Clears existing gradients.
2. Produces logits from the cached embeddings.
3. Calculates supervised, distillation, and anchor losses.
4. Backpropagates through the classifier head only.
5. Clips the gradient norm to 1.0.
6. Updates the classifier with AdamW.

At the end of every epoch, the cosine scheduler lowers the learning rate and
the complete validation set is scored.

## 20. Validation metrics and safety probes

Validation predictions use `argmax` over the two logits. The trainer calculates:

```text
drone recall    = correctly predicted drone windows / drone validation windows
no-drone recall = correctly predicted negative windows / negative validation windows
balanced accuracy = mean(drone recall, no-drone recall)
```

Balanced accuracy gives both classes equal importance even when their number of
windows differs.

### 20.1 Separate synthetic probes

Model-selection probes are negative synthetic sounds that differ from the
training guards:

- Silence
- Tones at 180, 440, 880, and 1,750 Hz
- Three white-noise clips
- One sweep from 150 to 2,400 Hz

The trainer records the maximum and mean drone softmax scores across these
probes. The maximum is used as the safety measurement.

## 21. Checkpoint selection

Epoch zero is the unmodified starting classifier. Its validation metrics and
probe scores are measured before training. The epoch-zero state is always kept
as a fallback.

The safety limit is:

```text
max(0.50, starting head's maximum probe score)
```

This means the desired safety limit is 0.50, but if the starting checkpoint is
already above 0.50, later epochs are required only to remain below the starting
maximum rather than immediately achieving the desired limit.

An epoch is safe only when its maximum probe score is strictly below that
limit. A safe epoch becomes the best checkpoint when either:

1. Balanced accuracy improves by more than 0.002, or
2. Balanced accuracy is no more than 0.002 below the current best and maximum
   probe score improves by more than 0.01.

Therefore the selector may accept a very small validation-accuracy decrease in
exchange for a meaningful reduction in synthetic negative score.

Early stopping occurs after eight safe epochs without an eligible improvement.
Unsafe epochs do not increase the stale counter because the code allows the
probe trend time to move back toward safety.

If no epoch qualifies, the starting epoch-zero classifier is saved.

## 22. Saved model artifacts

After training, the selected classifier state is restored inside the complete
AST model. Hugging Face then saves:

```text
model.safetensors
config.json
preprocessor_config.json
training_report.json
```

`model.safetensors` contains the entire AST checkpoint, including the unchanged
backbone and selected classification head. `config.json` defines the model
architecture and label mapping. `preprocessor_config.json` defines the AST
feature extraction settings.

The training report records:

- Starting checkpoint path
- Clip length and frame count
- Random seed
- Selected epoch
- Starting validation metrics
- Selected validation metrics
- Safety limit
- Number of training and validation windows
- Training and validation filenames for each class
- Type of split used for each class

The current report's free-text warning was written for an earlier dataset state
and can be stale even though the structured split fields reflect the actual run.

## 23. Evaluation pipeline

`src/evaluate.py` loads every row in the manifest and scores every file with the
same model-loading and window-scoring functions used by file inference.

It calculates both window-level and event-level metrics.

### 23.1 Window ROC AUC

All raw window scores are pooled and labeled according to their file. ROC AUC
is calculated from score ranks, with tie-aware ranking. This measures how often
a randomly selected drone window receives a higher score than a randomly
selected no-drone window across the manifest.

The current AUC is pooled by window, so sessions contributing many windows have
more influence than short sessions.

### 23.2 Event construction

For each file, evaluation applies the offline centered median filter, thresholds
the result, builds positive runs, and accepts only runs containing at least the
configured three windows.

Unlike standalone file inference, evaluation does not reduce the requirement
for short files. A file with fewer than three windows is excluded from
event-level detection and false-alarm measurements, though its windows can
still contribute to ROC AUC.

Each file is processed independently. Smoothing and consecutive-positive state
are reset at every file boundary, even when multiple one-second files came from
one original recording session.

### 23.3 False alarms per hour

For eligible no-drone files:

```text
false alarms/hour = total accepted positive runs / total negative hours
```

If zero alarms are observed, the evaluator prints a rule-of-three 95-percent
upper bound:

```text
upper bound = 3 / evaluated negative hours
```

For example, zero alarms in three hours does not prove that the true rate is
zero; it gives an approximate upper bound of one alarm per hour.

### 23.4 Detection rate

An eligible drone file is detected if it contains at least one accepted event.
The summary reports:

```text
detected drone files / eligible drone files
```

The per-session table shows file counts, total minutes, number of alert runs,
and detected eligible files.

### 23.5 Time to detect

The current evaluator calculates a detected file's latency from the start index
of its first accepted positive run:

```text
latency = run_start x hop_seconds + window_seconds
```

It then reports the median across detected files. This value marks when the
first positive window has become available. It does not add the additional hops
required to observe the complete consecutive-positive run, so it can be earlier
than the time at which live mode can actually emit the alert.

### 23.6 Threshold sweep

The evaluator repeats event summarization at these thresholds:

```text
0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90
```

For every threshold it reports false alarms/hour, alert count, detected drone
files, and median reported time to detect. It does not automatically choose or
save an operating threshold.

## 24. Interactive CLI workflow

Run:

```powershell
.venv\Scripts\python.exe src\drone_cli.py
```

The CLI loads the selected model once and supports:

| Command | Action |
|---|---|
| `<audio path>` | Analyze one file |
| `mic` | Select a microphone and monitor it |
| `mic <index>` | Monitor a specific input device |
| `captures` | List automatically saved alert clips |
| `train` | Rescan data, train a candidate, compare it, and offer promotion |
| `help` | Show commands |
| `exit` | Release model references and GPU cache, then close |

File analysis shows peak and mean smoothed scores, a compressed score timeline,
detected event ranges, processing time, and approximate real-time speed.

## 25. Interactive retraining and promotion

The CLI's `train` command executes four stages.

### Stage 1: Rescan

It scans `Data/`, rebuilds the manifest, displays session counts and durations,
and warns about placeholder `-unassigned` sessions. The user must confirm before
training starts.

### Stage 2: Fine-tune candidate

The active model is unloaded from the GPU. A new timestamped directory is
created under:

```text
models/candidates/YYYYMMDD-HHMMSS
```

Unless `--base-model` is given, the current active model is passed to the
trainer as the starting checkpoint. The candidate is never written directly
over the active model during training.

### Stage 3: Compare

The candidate and `models/baseline-v1` are both scored over the current
manifest. The CLI compares:

- False alarms per hour
- Total false alarms
- Number of drone files detected
- Median reported time to detect

It gives each improved metric +1, each worsened metric -1, and unchanged metric
0, then displays whether the overall count is better, equal, or worse.

This comparison uses the frozen `baseline-v1` directory, not necessarily the
currently active model from which the candidate was initialized.

### Stage 4: Promote

The user is always asked whether to promote the candidate, even when the
comparison says it is worse. If confirmed, the CLI removes the active model
directory and copies the candidate directory into its place. The candidate
directory remains under `models/candidates/`.

Finally, the CLI reloads the active model.

## 26. Current model and data state

At the time this explanation was written, the manifest contained:

```text
4,026 total files
1,341 drone files
2,685 no-drone files
approximately 0.50 hours of drone audio
approximately 0.96 hours of no-drone audio
11 derived drone session IDs
409 derived no-drone session IDs
```

Most imported files are approximately one second long. Because event evaluation
requires three windows at a 0.5-second hop, only files lasting at least about two
seconds can contribute to event-level metrics. At the current settings, only 13
manifest files are long enough: nine drone files and four no-drone files.

The active model's long-file subset produced, during the read-only review:

```text
window ROC AUC          = 0.9919
drone files detected   = 9 / 9
observed false alarms  = 0
negative audio used    = 0.212 hours
95% FA-rate upper bound = approximately 14.1 alarms/hour
```

The nine eligible positive files are not nine independent field sessions. They
include four AudioTrimmer files grouped as one source, three generated synthetic
drone recordings, one stock sound effect, and `audiox.wav`.

The `captures/` directory currently contains 11 trigger-selected microphone
clips. The active model still produces an accepted alert on all 11. This is
expected for clips saved specifically at alert time and cannot be converted
into a false-alarms-per-hour estimate. Their meaning depends on human labels: a
clip containing a real drone is a correct detection; a confirmed no-drone clip
is a hard-negative failure example.

## 27. Exact limitations of the current implementation

These are properties of the current system, not proposed fixes:

1. The AST backbone is completely frozen during local fine-tuning. Only 3,074
   head parameters can adapt to local data.
2. Training balances individual windows, not recording sessions or sound
   categories.
3. Generated augmentation is created once and cached, not regenerated per
   epoch.
4. Files shorter than one second are ignored by training window generation but
   can be padded and scored during inference.
5. Manifest hashes are recorded but duplicate audio is not automatically
   removed or grouped by hash.
6. File-level folder labels are applied to every window; there are no temporal
   event annotations inside long files.
7. Offline file/evaluation smoothing is centered, while live smoothing is
   causal.
8. File inference, event evaluation, and live inference handle short sequences
   differently.
9. Event evaluation resets alert state at every small file boundary.
10. Pooled ROC AUC gives more weight to sessions containing more windows.
11. Reported evaluation latency is earlier than the actual three-positive live
    alert time.
12. The threshold of 0.5 is a configurable default, not an operating point
    automatically calibrated to a required false-alarm rate.
13. Synthetic negative probes test simple silence, tone, noise, and sweep
    behavior; they do not cover every real hard-negative sound.
14. CLI candidate comparison is against `baseline-v1`, not necessarily against
    the currently active checkpoint.
15. CLI promotion remains a manual choice even after a worse comparison.
16. Repeated CLI fine-tuning starts from the active model by default, so local
    classifier changes can accumulate across retraining runs.

## 28. Commands

Analyze one file:

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py "C:\path\to\audio.wav"
```

Use the persistent CLI:

```powershell
.venv\Scripts\python.exe src\drone_cli.py
```

Fine-tune directly from the upstream model:

```powershell
.venv\Scripts\python.exe src\finetune_samid.py
```

Rebuild the manifest:

```powershell
.venv\Scripts\python.exe src\evaluate.py --scan
```

Evaluate the active model:

```powershell
.venv\Scripts\python.exe src\evaluate.py --model models\samid-finetuned
```

Run built-in logic checks:

```powershell
.venv\Scripts\python.exe src\pretrained_samid_detector.py --selfcheck
.venv\Scripts\python.exe src\finetune_samid.py --selfcheck
.venv\Scripts\python.exe src\evaluate.py --selfcheck
.venv\Scripts\python.exe src\drone_cli.py --selfcheck
```

## 29. Complete system summary

The project converts audio to one-second normalized mel spectrograms and uses a
pretrained 12-layer AST to extract a learned 768-value representation. A small
layer-normalization and dense classification head converts that representation
into drone and no-drone scores. Long recordings and microphone streams are
handled as overlapping one-second windows. Scores are smoothed, thresholded,
and required to remain positive for multiple windows before an event is
declared.

Local fine-tuning does not alter AST. It splits data by inferred recording
session, creates fixed augmented copies, converts all audio into cached AST
embeddings, and trains the 3,074-parameter head using weighted supervised loss,
knowledge distillation, and an anchor toward the starting classifier. Epochs
are selected using balanced validation accuracy plus a synthetic-negative
safety gate, with the starting head retained as a fallback.

Evaluation maintains a manifest with labels, session groups, durations, and
hashes. It reports window ROC AUC and file-event metrics including false alarms
per hour, detection rate, time to detect, and a threshold sweep. The interactive
CLI connects inference, microphone monitoring, alert capture, candidate
training, baseline comparison, and manual promotion into one workflow.

That is the complete behavior of the current system. The next stage can use
this document as the reference for deciding which data, evaluation, training,
and deployment behaviors should be changed.
