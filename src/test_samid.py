r"""Compare the original and adapted SAMID models on identical audio.

The default folders are training data, so results are clearly marked as a
memorisation check.  Pass --independent only when Data/ contains recordings
from sessions that were never used for training.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import chirp
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrained_samid_detector import (  # noqa: E402
    BASE_MODEL,
    FINETUNED_MODEL,
    dbfs,
    drone_index,
    load_audio,
    positive_runs,
    score_chunks,
    smooth_scores,
    windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".aiff", ".aif")
WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
THRESHOLD = 0.5
MEDIAN_KERNEL = 5
CONSECUTIVE = 3
BATCH_SIZE = 8


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA is unavailable. Use the project's .venv Python.")
    return torch.device("cuda")


def metrics(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    tp = int(((pred == 1) & (true == 1)).sum())
    tn = int(((pred == 0) & (true == 0)).sum())
    fp = int(((pred == 1) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum())
    drone_recall = tp / max(tp + fn, 1)
    no_drone_recall = tn / max(tn + fp, 1)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / max(len(true), 1),
        "balanced_accuracy": (drone_recall + no_drone_recall) / 2,
        "recall": drone_recall,
        "specificity": no_drone_recall,
        "precision": tp / max(tp + fp, 1),
    }


def gather(data_dir: Path, sr: int, size: int, hop: int):
    dataset = []
    for folder_name, label in (("Drone", "drone"), ("NoDrone", "no_drone")):
        folder = data_dir / folder_name
        if not folder.is_dir():
            sys.exit(f"ERROR: folder not found: {folder}")
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS)
        if not paths:
            sys.exit(f"ERROR: no audio files in {folder}")
        for path in paths:
            audio = load_audio(path, sr)[0]
            dataset.append((label, path.name, windows(audio, size, hop)))
    return dataset


def probes(sr: int, size: int):
    rng = np.random.default_rng(2026)
    t = np.arange(size, dtype=np.float32) / sr
    white = (rng.standard_normal(size) * 0.05).astype(np.float32)
    pink = np.cumsum(rng.standard_normal(size)).astype(np.float32)
    pink = pink / (np.max(np.abs(pink)) + 1e-9) * 0.08
    return {
        "digital silence": np.zeros(size, dtype=np.float32),
        "white noise": white,
        "pink-ish noise": pink.astype(np.float32),
        "440 Hz tone": (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
        "150-2400 Hz chirp": (0.15 * chirp(t, f0=150, f1=2400, t1=1.0)).astype(np.float32),
    }


def evaluate_model(model_path, data_dir, device, args):
    extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path).to(device).eval()
    drone_id = drone_index(model.config.id2label)
    sr = int(extractor.sampling_rate)
    size = int(round(WINDOW_SECONDS * sr))
    hop = int(round(HOP_SECONDS * sr))
    dataset = gather(data_dir, sr, size, hop)

    true, pred, per_file = [], [], []
    for label, name, chunks in dataset:
        raw = score_chunks(model, extractor, chunks, drone_id, device, sr, args.batch_size, -200.0)
        filtered = smooth_scores(raw, MEDIAN_KERNEL)
        truth = 1 if label == "drone" else 0
        true.extend([truth] * len(filtered))
        pred.extend((filtered >= args.threshold).astype(int).tolist())
        runs = positive_runs(filtered, args.threshold)
        detected = any(stop - start >= min(CONSECUTIVE, len(filtered)) for start, stop in runs)
        per_file.append(
            {
                "label": label,
                "name": name,
                "mean": float(np.mean(filtered)),
                "max": float(np.max(filtered)),
                "detected": detected,
                "windows": len(filtered),
            }
        )

    probe_audio = probes(sr, size)
    probe_values = list(probe_audio.values())
    probe_scores = score_chunks(
        model, extractor, probe_values, drone_id, device, sr, args.batch_size, -200.0
    )
    result = {
        "metrics": metrics(true, pred),
        "per_file": per_file,
        "probe_scores": dict(zip(probe_audio, probe_scores)),
        "windows": len(true),
    }
    del model
    torch.cuda.empty_cache()
    return result


def main(args):
    device = require_cuda()
    data_dir = Path(args.data_dir).resolve()
    models = {"original": BASE_MODEL}
    if FINETUNED_MODEL.is_dir():
        models["fine-tuned"] = str(FINETUNED_MODEL)

    print("=" * 66)
    print(" SAMID MODEL COMPARISON - 1s WINDOWS / 0.5s HOP")
    print("=" * 66)
    print(f"GPU:  {torch.cuda.get_device_name(0)}")
    print(f"Data: {data_dir}")
    if not args.independent:
        print("\nWARNING: these are training-session recordings. Scores measure memorisation, not field accuracy.")

    results = {}
    for name, path in models.items():
        print(f"\nEvaluating {name}: {path}", flush=True)
        results[name] = evaluate_model(path, data_dir, device, args)

    for name, result in results.items():
        m = result["metrics"]
        print("\n" + "=" * 66)
        print(name.upper())
        print("=" * 66)
        print(
            f"Windows: {result['windows']} | balanced accuracy {m['balanced_accuracy'] * 100:.1f}% | "
            f"recall {m['recall'] * 100:.1f}% | specificity {m['specificity'] * 100:.1f}% | "
            f"precision {m['precision'] * 100:.1f}%"
        )
        print(f"Confusion: TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']}")
        print("Per file:")
        for item in result["per_file"]:
            correct = item["detected"] == (item["label"] == "drone")
            print(
                f"  [{'ok' if correct else 'BAD':3s}] {item['name'][:36]:36s} {item['label']:9s} "
                f"mean={item['mean'] * 100:5.1f}% max={item['max'] * 100:5.1f}% "
                f"event={'yes' if item['detected'] else 'no'}"
            )

    print("\n" + "=" * 66)
    print("OUT-OF-DISTRIBUTION SAFETY PROBES (all should be below threshold)")
    print("=" * 66)
    probe_names = list(next(iter(results.values()))["probe_scores"])
    print(f"{'probe':24s}" + "".join(f"{name:>16s}" for name in results))
    for probe_name in probe_names:
        values = "".join(f"{results[name]['probe_scores'][probe_name] * 100:15.1f}%" for name in results)
        print(f"{probe_name:24s}{values}")

    failed = [
        (model_name, probe_name, score)
        for model_name, result in results.items()
        for probe_name, score in result["probe_scores"].items()
        if score >= args.threshold
    ]
    if failed:
        print("\nFAILED PROBES:")
        for model_name, probe_name, score in failed:
            print(f"  {model_name}: {probe_name} = {score * 100:.1f}%")
    else:
        print("\nAll probes passed.")


def _selfcheck():
    m = metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["balanced_accuracy"] == 0.5
    p = probes(16_000, 16_000)
    assert len(p) == 5 and all(x.dtype == np.float32 and len(x) == 16_000 for x in p.values())
    assert dbfs(np.zeros(16_000, dtype=np.float32)) < -100
    print("selfcheck ok")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "Data"))
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--independent",
        action="store_true",
        help="mark the supplied data as sessions never used during training",
    )
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.batch_size < 1:
        parser.error("threshold must be in (0,1) and batch-size must be positive")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.selfcheck:
        _selfcheck()
    else:
        main(arguments)
