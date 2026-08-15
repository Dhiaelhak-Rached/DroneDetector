r"""Detect acoustic drones with SAMID using robust sliding-window inference.

The upstream model expects 1-second clips and recommends a 0.5-second hop,
median smoothing, and multiple consecutive positive windows.  This script uses
that recipe instead of averaging 10-second chunks, which could hide brief drone
events or turn one noisy score into a file-level alarm.

Usage:
    .venv\Scripts\python.exe src\pretrained_samid_detector.py path\to\audio.wav
"""

from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from transformers.utils import logging as hf_logging

# Weights load from a local directory in well under a second; the bar only
# collides with our own progress output.
hf_logging.disable_progress_bar()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINETUNED_MODEL = PROJECT_ROOT / "models" / "samid-finetuned"
BASE_MODEL = "Rashidbm/samid-drone-detector"
DEFAULT_AUDIO_FILE = PROJECT_ROOT / "Data" / "Drone" / "4-[AudioTrimmer.com].wav"

WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
DRONE_THRESHOLD = 0.5
MEDIAN_KERNEL = 5
CONSECUTIVE_WINDOWS = 3
SILENCE_DBFS = -55.0
BATCH_SIZE = 32
MODEL_FRAMES = 128

# Ampere and later run fp32 matmuls on the tensor cores when this is on: same
# 8-bit exponent, mantissa cut to 10 bits, so roughly 1e-3 relative error on a
# value we threshold at 0.5.  Unlike fp16 the dynamic range is untouched.
torch.backends.cuda.matmul.allow_tf32 = True


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        sys.exit(
            "ERROR: CUDA is unavailable. Use the project's .venv Python and verify "
            "that its PyTorch installation has CUDA support."
        )
    return torch.device("cuda")


def position_index(freq_patches: int, old_time: int, new_time: int) -> list[int]:
    """Which position embeddings survive a shorter spectrogram.

    Patches are flattened frequency-major -- sequence index is
    `2 + f * old_time + t`, after the cls and distillation tokens -- so keeping
    the first `new_time` time steps is a strided gather, NOT a head slice.  A
    contiguous slice keeps the wrong patches and degrades the model silently.
    """
    return [0, 1] + [
        2 + f * old_time + t for f in range(freq_patches) for t in range(new_time)
    ]


def trim_frames(model, frames: int) -> None:
    """Shrink the model's spectrogram window in place.

    The checkpoint is built for 1024 frames (10.24s) but every clip is 1 second
    = 98 frames, so ~90% of each forward pass is padding -- and `do_normalize`
    maps that padding to a constant +0.467 rather than zero, so attention still
    pays for it.  128 frames takes the sequence from 1214 tokens to 146.
    """
    config = model.config
    embeddings = model.audio_spectrogram_transformer.embeddings
    freq_patches = (config.num_mel_bins - config.patch_size) // config.frequency_stride + 1
    old_time = (config.max_length - config.patch_size) // config.time_stride + 1
    new_time = (frames - config.patch_size) // config.time_stride + 1
    keep = position_index(freq_patches, old_time, new_time)
    kept = embeddings.position_embeddings.data[:, keep, :].clone()
    embeddings.position_embeddings = torch.nn.Parameter(kept)
    config.max_length = frames


def load_detector(model_path, device, frames: int = MODEL_FRAMES, dtype=torch.float16):
    """Load the AST and feature extractor, trimmed and cast for inference."""
    extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path)
    if frames and frames < model.config.max_length:
        trim_frames(model, frames)
        extractor.max_length = frames
    return extractor, model.to(device, dtype).eval()


def drone_index(id2label: dict) -> int:
    for idx, name in id2label.items():
        clean = str(name).lower().replace("-", "_").replace(" ", "_")
        if "drone" in clean and not clean.startswith(("no", "non")):
            return int(idx)
    raise ValueError(f"no drone class found in model labels: {id2label}")


def load_audio(path: str | os.PathLike, target_sr: int) -> tuple[np.ndarray, int]:
    audio, source_sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if source_sr != target_sr:
        ratio = Fraction(target_sr, source_sr).limit_denominator(1000)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    if not np.isfinite(audio).all():
        raise ValueError(f"audio contains non-finite samples: {path}")
    return audio, source_sr


def windows(
    audio: np.ndarray,
    size: int,
    hop: int | None = None,
    min_fraction: float = 0.5,
) -> list[np.ndarray]:
    """Sliding windows, retaining a useful tail and padding only when necessary."""
    hop = size if hop is None else hop
    if len(audio) <= size:
        return [np.asarray(audio, dtype=np.float32)]
    starts = list(range(0, len(audio) - size + 1, hop))
    chunks = [np.asarray(audio[i : i + size], dtype=np.float32) for i in starts]
    next_start = starts[-1] + hop
    tail = audio[next_start:]
    if starts[-1] + size < len(audio) and len(tail) >= int(size * min_fraction):
        chunks.append(np.asarray(tail, dtype=np.float32))
    return chunks


def dbfs(audio: np.ndarray) -> float:
    value = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
    return 20.0 * np.log10(value)


@torch.inference_mode()
def score_chunks(model, extractor, chunks, drone_id, device, sr, batch_size, silence_dbfs):
    # Digital/near silence contains no acoustic evidence, and AST padding can
    # still assign it a non-zero class probability.  Gate it out *before* the
    # forward pass; on quiet monitoring that skips most windows entirely.
    scores = [0.0] * len(chunks)
    audible = [index for index, chunk in enumerate(chunks) if dbfs(chunk) >= silence_dbfs]
    for start in range(0, len(audible), batch_size):
        batch = audible[start : start + batch_size]
        inputs = extractor([chunks[i] for i in batch], sampling_rate=sr, return_tensors="pt")
        values = inputs["input_values"].to(device, model.dtype)
        probabilities = torch.softmax(model(input_values=values).logits, dim=-1)[:, drone_id]
        for index, probability in zip(batch, probabilities.float().cpu().numpy()):
            scores[index] = float(probability)
    return scores


def smooth_scores(scores: list[float], kernel: int) -> np.ndarray:
    if not scores:
        return np.empty(0, dtype=np.float32)
    kernel = max(1, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return median_filter(np.asarray(scores, dtype=np.float32), size=kernel, mode="nearest")


def positive_runs(scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, positive in enumerate(scores >= threshold):
        if positive and start is None:
            start = index
        elif not positive and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(scores)))
    return runs


def main(args: argparse.Namespace) -> None:
    audio_path = Path(args.audio_file).resolve()
    if not audio_path.is_file():
        sys.exit(f"ERROR: audio file not found: {audio_path}")
    model_path = args.model
    device = require_cuda()

    print("=" * 58)
    print(" SAMID ACOUSTIC DRONE DETECTOR")
    print("=" * 58)
    print(f"Model: {model_path}")
    print(f"GPU:   {torch.cuda.get_device_name(0)}")

    dtype = torch.float32 if args.fp32 else torch.float16
    extractor, model = load_detector(model_path, device, args.frames, dtype)
    drone_id = drone_index(model.config.id2label)
    print(f"Speed: {args.frames} frames, {str(dtype).split('.')[-1]}, batch {args.batch_size}")
    sr = int(extractor.sampling_rate)
    size = int(round(args.window_seconds * sr))
    hop = int(round(args.hop_seconds * sr))
    if size < 1 or hop < 1:
        sys.exit("ERROR: window and hop durations must be positive")

    audio, source_sr = load_audio(audio_path, sr)
    chunks = windows(audio, size, hop)
    raw_scores = score_chunks(
        model, extractor, chunks, drone_id, device, sr, args.batch_size, args.silence_dbfs
    )
    filtered = smooth_scores(raw_scores, args.median_kernel)
    runs = positive_runs(filtered, args.threshold)
    required = min(args.consecutive, len(filtered))
    accepted = [(start, stop) for start, stop in runs if stop - start >= required]
    detected = bool(accepted)

    print(f"\nAudio: {audio_path.name}")
    print(f"Rate:  {source_sr} Hz -> {sr} Hz; duration {len(audio) / sr:.2f}s")
    print(
        f"Scan:  {args.window_seconds:.2f}s windows / {args.hop_seconds:.2f}s hop; "
        f"median {args.median_kernel}; require {required} consecutive"
    )
    print(f"Scores: mean {np.mean(filtered) * 100:.1f}%, max {np.max(filtered) * 100:.1f}%")

    if accepted:
        print("\nDetected event(s):")
        for start, stop in accepted:
            begin_seconds = start * args.hop_seconds
            end_seconds = min(
                len(audio) / sr,
                (stop - 1) * args.hop_seconds + args.window_seconds,
            )
            peak = float(np.max(filtered[start:stop]))
            print(f"  {begin_seconds:7.2f}s - {end_seconds:7.2f}s  peak={peak * 100:5.1f}%")

    print("\n" + "=" * 58)
    print(f"Prediction: {'DRONE DETECTED' if detected else 'NO DRONE DETECTED'}")
    print("=" * 58)


def _selfcheck() -> None:
    # Frequency-major layout: the second frequency row restarts at old_time,
    # so a contiguous slice (2,3,4...) would keep the wrong patches entirely.
    keep = position_index(12, 101, 12)
    assert len(keep) == 146
    assert keep[:4] == [0, 1, 2, 3]
    assert keep[13] == 13 and keep[14] == 103
    assert keep[-1] == 2 + 11 * 101 + 11
    assert len(set(keep)) == len(keep)
    assert position_index(12, 101, 101) == list(range(1214))

    assert drone_index({0: "no_drone", 1: "drone"}) == 1
    assert drone_index({"0": "Drone", "1": "Background"}) == 0
    assert len(windows(np.zeros(2500, dtype=np.float32), 1000, 500)) == 4
    assert len(windows(np.zeros(2200, dtype=np.float32), 1000, 500)) == 4
    assert len(windows(np.zeros(500, dtype=np.float32), 1000, 500)) == 1
    assert positive_runs(np.asarray([0.1, 0.6, 0.8, 0.2, 0.9]), 0.5) == [(1, 3), (4, 5)]
    assert np.allclose(smooth_scores([0.1, 0.9, 0.1], 3), [0.1, 0.1, 0.1])
    print("selfcheck ok")


def parse_args() -> argparse.Namespace:
    default_model = str(FINETUNED_MODEL) if FINETUNED_MODEL.is_dir() else BASE_MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_file", nargs="?", default=str(DEFAULT_AUDIO_FILE))
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--threshold", type=float, default=DRONE_THRESHOLD)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--hop-seconds", type=float, default=HOP_SECONDS)
    parser.add_argument("--median-kernel", type=int, default=MEDIAN_KERNEL)
    parser.add_argument("--consecutive", type=int, default=CONSECUTIVE_WINDOWS)
    parser.add_argument("--silence-dbfs", type=float, default=SILENCE_DBFS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--frames", type=int, default=MODEL_FRAMES,
        help="spectrogram frames kept; 1 second of audio occupies 98",
    )
    parser.add_argument("--fp32", action="store_true", help="disable fp16 inference")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if args.median_kernel < 1 or args.consecutive < 1 or args.batch_size < 1:
        parser.error("median-kernel, consecutive, and batch-size must be positive")
    if args.frames < int(WINDOW_SECONDS * 100) or args.frames % 2:
        parser.error("frames must be even and cover the window (>=98 for 1 second)")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.selfcheck:
        _selfcheck()
    else:
        main(arguments)
