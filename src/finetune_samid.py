r"""Conservatively adapt the SAMID AST drone detector to local recordings.

The upstream model was trained on 1-second clips.  This trainer keeps the AST
backbone frozen, caches its embeddings, and only adapts the 3,074-parameter
classification head.  Model selection uses balanced validation accuracy and a
safety gate made from out-of-distribution synthetic sounds.  If no epoch beats
the original model without breaking that gate, the original head is saved.

Usage:
    .venv\Scripts\python.exe src\finetune_samid.py
    .venv\Scripts\python.exe src\finetune_samid.py --selfcheck
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import chirp, resample_poly
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrained_samid_detector import MODEL_FRAMES, trim_frames  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "samid-finetuned"
DEFAULT_MANIFEST = PROJECT_ROOT / "eval" / "manifest.csv"
MODEL_NAME = "Rashidbm/samid-drone-detector"
MIN_VALIDATION_WINDOWS = 30
SAFETY_FLOOR = 0.50

CLIP_SECONDS = 1.0
TRAIN_HOP_SECONDS = 1.0
VAL_HOP_SECONDS = 1.0
HOLDOUT_FRACTION = 0.2
EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
LABEL_SMOOTHING = 0.05
DISTILL_WEIGHT = 0.25
ANCHOR_WEIGHT = 0.10
PATIENCE = 8
MAX_CLASS_RATIO = 1.5
SEED = 1337
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".aiff", ".aif")


@dataclass
class SplitResult:
    train: list[np.ndarray]
    val: list[np.ndarray]
    train_files: list[str]
    val_files: list[str]
    split_kind: str


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        sys.exit(
            "ERROR: CUDA is unavailable. This AST trainer intentionally requires "
            "a CUDA GPU. Use the project's .venv Python and check your PyTorch build."
        )
    return torch.device("cuda")


def load_audio(path: Path, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != target_sr:
        ratio = Fraction(target_sr, sr).limit_denominator(1000)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    if not np.isfinite(audio).all():
        raise ValueError(f"non-finite samples in {path}")
    return audio


def sliding_windows(
    audio: np.ndarray,
    size: int,
    hop: int,
    start: int = 0,
    stop: int | None = None,
) -> list[np.ndarray]:
    """Return only complete windows; AST pads each 1-second clip internally."""
    stop = len(audio) if stop is None else min(stop, len(audio))
    if stop - start < size:
        return []
    return [
        np.asarray(audio[i : i + size], dtype=np.float32)
        for i in range(start, stop - size + 1, hop)
    ]


def choose_group_holdout(paths: list[Path], durations: dict[Path, int], fraction: float) -> set[Path]:
    """Choose whole files whose combined duration is closest to the target.

    Exhaustive selection is used for small folders.  This is deterministic and
    avoids leaking overlapping windows from one file across train/validation.
    """
    if len(paths) < 2:
        return set()
    target = sum(durations.values()) * fraction
    candidates: list[tuple[float, int, tuple[Path, ...]]] = []
    if len(paths) <= 12:
        for count in range(1, len(paths)):
            for subset in itertools.combinations(paths, count):
                candidates.append((abs(sum(durations[p] for p in subset) - target), count, subset))
        return set(min(candidates, key=lambda item: (item[0], item[1], tuple(map(str, item[2]))))[2])

    ordered = sorted(paths, key=lambda p: (-durations[p], str(p)))
    selected: set[Path] = set()
    total = 0
    for path in ordered:
        if total < target:
            selected.add(path)
            total += durations[path]
    if len(selected) == len(paths):
        selected.remove(min(selected, key=lambda p: durations[p]))
    return selected


def load_sessions(manifest_path: Path) -> dict[Path, str]:
    """Map each audio file to its recording session, if a manifest exists."""
    if not manifest_path.is_file():
        return {}
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        return {
            (PROJECT_ROOT / row["path"]).resolve(): row["session_id"]
            for row in csv.DictReader(handle)
        }


def split_class_folder(folder: Path, sr: int, size: int, sessions: dict | None = None) -> SplitResult:
    if not folder.is_dir():
        sys.exit(f"ERROR: folder not found: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not paths:
        sys.exit(f"ERROR: no supported audio files in {folder}")

    audio_by_path = {}
    for path in paths:
        try:
            audio = load_audio(path, sr)
        except (sf.SoundFileError, OSError, ValueError) as error:
            print(f"  WARNING: skipping unreadable audio: {path.name} ({error})")
            continue
        if len(audio) == 0:
            print(f"  WARNING: skipping empty audio: {path.name}")
            continue
        audio_by_path[path] = audio

    paths = sorted(audio_by_path)
    if not paths:
        sys.exit(f"ERROR: no readable audio files in {folder}")
    durations = {path: len(audio) for path, audio in audio_by_path.items()}
    train_hop = int(TRAIN_HOP_SECONDS * sr)
    val_hop = int(VAL_HOP_SECONDS * sr)

    # Windows from one recording occasion are not independent samples, so the
    # holdout is taken at session granularity.  With no manifest every file is
    # its own group, which reproduces the previous whole-file behaviour.
    sessions = sessions or {}
    group_of = {path: sessions.get(path.resolve(), path.name) for path in paths}
    groups = sorted(set(group_of.values()))

    if len(groups) >= 2:
        members: dict[str, list[Path]] = {group: [] for group in groups}
        for path in paths:
            members[group_of[path]].append(path)
        group_durations = {
            group: sum(durations[p] for p in member) for group, member in members.items()
        }
        val_groups = choose_group_holdout(groups, group_durations, HOLDOUT_FRACTION)
        val_paths = {path for group in val_groups for path in members[group]}
        train_paths = set(paths) - val_paths
        train = [
            chunk
            for path in paths
            if path in train_paths
            for chunk in sliding_windows(audio_by_path[path], size, train_hop)
        ]
        val = [
            chunk
            for path in paths
            if path in val_paths
            for chunk in sliding_windows(audio_by_path[path], size, val_hop)
        ]
        held = ", ".join(sorted(val_groups))
        return SplitResult(
            train,
            val,
            [p.name for p in paths if p in train_paths],
            [p.name for p in paths if p in val_paths],
            f"session holdout ({len(groups)} sessions, held out: {held})",
        )

    # One recording cannot provide an independent validation session.  Keep a
    # one-window guard band so adjacent samples cannot overlap across the split.
    path = paths[0]
    audio = audio_by_path[path]
    cut = int(len(audio) * (1 - HOLDOUT_FRACTION))
    train_stop = cut - size // 2
    val_start = cut + size // 2
    train = sliding_windows(audio, size, train_hop, 0, train_stop)
    val = sliding_windows(audio, size, val_hop, val_start, len(audio))
    return SplitResult(train, val, [path.name], [path.name], "time holdout with 1-second guard")


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    scale = rms(signal) / (rms(noise) * (10 ** (snr_db / 20.0)) + 1e-12)
    mixed = signal + noise * scale
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def augment_clip(
    clip: np.ndarray,
    rng: np.random.Generator,
    background: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Mild symmetric augmentation plus optional real-background overlay."""
    out = clip.astype(np.float32, copy=True)
    out *= float(10 ** (rng.uniform(-6.0, 6.0) / 20.0))
    out = np.roll(out, int(rng.integers(0, len(out))))
    if background:
        out = mix_at_snr(out, background[int(rng.integers(0, len(background)))], rng.uniform(3.0, 18.0))
    elif rng.random() < 0.5:
        noise = rng.standard_normal(len(out)).astype(np.float32)
        out = mix_at_snr(out, noise, rng.uniform(20.0, 35.0))
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out *= 0.99 / peak
    return out.astype(np.float32)


def synthetic_negatives(sr: int, size: int, seed: int, training: bool) -> list[np.ndarray]:
    """Sounds that are definitely not drones; train/test frequencies differ."""
    rng = np.random.default_rng(seed)
    t = np.arange(size, dtype=np.float32) / sr
    freqs = (120, 260, 510, 1030, 2100) if training else (180, 440, 880, 1750)
    clips = [np.zeros(size, dtype=np.float32)]
    for frequency in freqs:
        phase = float(rng.uniform(0, 2 * np.pi))
        clips.append((0.15 * np.sin(2 * np.pi * frequency * t + phase)).astype(np.float32))
    noise_copies = 8 if training else 3
    for _ in range(noise_copies):
        white = rng.standard_normal(size).astype(np.float32)
        clips.append((white * rng.uniform(0.01, 0.10)).astype(np.float32))
    sweep_pairs = ((80, 3000), (3000, 80), (300, 1200)) if training else ((150, 2400),)
    for low, high in sweep_pairs:
        clips.append((0.12 * chirp(t, f0=low, f1=high, t1=CLIP_SECONDS)).astype(np.float32))
    return clips


def cap_majority(
    drone: list[np.ndarray], no_drone: list[np.ndarray], rng: np.random.Generator
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    max_negative = max(1, int(len(drone) * MAX_CLASS_RATIO))
    if len(no_drone) <= max_negative:
        return drone, no_drone
    indices = np.sort(rng.choice(len(no_drone), size=max_negative, replace=False))
    return drone, [no_drone[int(i)] for i in indices]


@torch.inference_mode()
def encode_chunks(model, extractor, chunks, device, sr, batch_size, description):
    """Run the frozen AST once and cache compact 768-value embeddings."""
    outputs = []
    total_batches = math.ceil(len(chunks) / batch_size)
    model.audio_spectrogram_transformer.eval()
    for batch_number, start in enumerate(range(0, len(chunks), batch_size), 1):
        batch = chunks[start : start + batch_size]
        values = extractor(batch, sampling_rate=sr, return_tensors="pt")["input_values"].to(device)
        pooled = model.audio_spectrogram_transformer(input_values=values).pooler_output
        outputs.append(pooled.cpu())
        if batch_number == 1 or batch_number % 25 == 0 or batch_number == total_batches:
            print(f"  {description}: batch {batch_number}/{total_batches}", flush=True)
    return torch.cat(outputs) if outputs else torch.empty((0, model.config.hidden_size))


@torch.inference_mode()
def evaluate_head(classifier, embeddings, labels, drone_id, probe_embeddings):
    classifier.eval()
    logits = classifier(embeddings)
    predictions = logits.argmax(dim=-1)
    recalls = {}
    for cls in (0, 1):
        mask = labels == cls
        recalls[cls] = float((predictions[mask] == cls).float().mean()) if mask.any() else float("nan")
    balanced = float(np.nanmean(list(recalls.values())))
    probe_scores = torch.softmax(classifier(probe_embeddings), dim=-1)[:, drone_id].cpu().numpy()
    return {
        "balanced_accuracy": balanced,
        "drone_recall": recalls[drone_id],
        "no_drone_recall": recalls[1 - drone_id],
        "max_probe_score": float(np.max(probe_scores)),
        "mean_probe_score": float(np.mean(probe_scores)),
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = require_cuda()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    print("=" * 62)
    print(" CONSERVATIVE SAMID FINE-TUNING (FROZEN AST BACKBONE)")
    print("=" * 62)
    print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"Data:   {data_dir}")
    print(f"Output: {output_dir}\n")

    extractor = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModelForAudioClassification.from_pretrained(args.model).to(device)
    model.eval()
    for parameter in model.audio_spectrogram_transformer.parameters():
        parameter.requires_grad = False

    # The head must be fitted to the same spectrogram length inference uses,
    # or it learns from 1024-frame embeddings and is then shown 128-frame ones.
    if args.frames and args.frames < model.config.max_length:
        trim_frames(model, args.frames)
        extractor.max_length = args.frames

    drone_id = int(model.config.label2id["drone"])
    no_drone_id = int(model.config.label2id["no_drone"])
    sr = int(extractor.sampling_rate)
    size = int(round(CLIP_SECONDS * sr))
    print(f"Labels: {model.config.id2label}; clip={CLIP_SECONDS:.1f}s at {sr} Hz")
    print(f"Frames: {model.config.max_length} (inference must match)")

    sessions = load_sessions(Path(args.manifest))
    if sessions:
        print(f"Sessions: {len(set(sessions.values()))} from {args.manifest}")
        placeholder = sorted({s for s in sessions.values() if s.endswith("-unassigned")})
        if placeholder:
            print(f"  WARNING: unassigned session(s): {', '.join(placeholder)}")
    else:
        print(f"Sessions: no manifest at {args.manifest}; falling back to whole-file holdout")

    drone_split = split_class_folder(data_dir / "Drone", sr, size, sessions)
    negative_split = split_class_folder(data_dir / "NoDrone", sr, size, sessions)
    for label, split in (("drone", drone_split), ("no_drone", negative_split)):
        print(f"\n{label}: {len(split.train)} train / {len(split.val)} validation windows")
        print(f"  split: {split.split_kind}")
        print(f"  train files: {', '.join(split.train_files)}")
        print(f"  val files:   {', '.join(split.val_files)}")
        if len(split.val) < MIN_VALIDATION_WINDOWS:
            print(
                f"  WARNING: {len(split.val)} validation windows is too few to measure "
                f"anything (<{MIN_VALIDATION_WINDOWS}). Collect more {label} sessions."
            )
    if not drone_split.train or not negative_split.train or not drone_split.val or not negative_split.val:
        sys.exit("ERROR: each class needs at least one full 1-second train and validation window")

    drone_train, negative_train = cap_majority(drone_split.train, negative_split.train, rng)
    # One independently augmented copy per real clip.  Drone copies are mixed
    # with real background at varied SNRs, matching the upstream training recipe.
    augmented_drone = [augment_clip(x, rng, negative_train) for x in drone_train]
    augmented_negative = [augment_clip(x, rng) for x in negative_train]
    guard_negatives = synthetic_negatives(sr, size, args.seed + 10, training=True)

    train_chunks = drone_train + augmented_drone + negative_train + augmented_negative + guard_negatives
    train_labels = torch.tensor(
        [drone_id] * (len(drone_train) + len(augmented_drone))
        + [no_drone_id] * (len(negative_train) + len(augmented_negative) + len(guard_negatives)),
        dtype=torch.long,
    )
    val_chunks = drone_split.val + negative_split.val
    val_labels = torch.tensor(
        [drone_id] * len(drone_split.val) + [no_drone_id] * len(negative_split.val), dtype=torch.long
    )
    probe_chunks = synthetic_negatives(sr, size, args.seed + 20, training=False)
    print(
        f"\nAfter balancing/augmentation: {len(train_chunks)} train windows "
        f"({int((train_labels == drone_id).sum())} drone, "
        f"{int((train_labels == no_drone_id).sum())} no_drone)"
    )

    train_embeddings = encode_chunks(
        model, extractor, train_chunks, device, sr, args.batch_size, "train embeddings"
    )
    val_embeddings = encode_chunks(
        model, extractor, val_chunks, device, sr, args.batch_size, "validation embeddings"
    )
    probe_embeddings = encode_chunks(
        model, extractor, probe_chunks, device, sr, args.batch_size, "safety probes"
    )
    del train_chunks, val_chunks, probe_chunks
    torch.cuda.empty_cache()

    # Head training is tiny and faster on CPU after the expensive backbone pass.
    classifier = model.classifier.cpu()
    initial_state = {k: v.detach().clone() for k, v in classifier.state_dict().items()}
    anchor = {name: parameter.detach().clone() for name, parameter in classifier.named_parameters()}
    with torch.inference_mode():
        teacher_logits = classifier(train_embeddings).detach()

    counts = torch.tensor([float((train_labels == cls).sum()) for cls in (0, 1)])
    class_weights = len(train_labels) / (2 * counts.clamp(min=1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loader = DataLoader(
        TensorDataset(train_embeddings, train_labels, teacher_logits),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    baseline = evaluate_head(classifier, val_embeddings, val_labels, drone_id, probe_embeddings)
    # A probe at or above the 0.5 decision threshold is a false alarm, so that
    # is the target.  But an absolute gate is unreachable whenever the starting
    # head already scores above it -- which it does at shorter spectrograms --
    # and an unreachable gate silently rejects every epoch forever, making the
    # trainer a no-op.  Fall back to "never worse than what we started with".
    safety_limit = max(SAFETY_FLOOR, baseline["max_probe_score"])
    best_metrics = baseline.copy()
    best_state = initial_state
    best_epoch = 0
    stale = 0
    print(
        "\nBaseline: balanced accuracy "
        f"{baseline['balanced_accuracy'] * 100:.1f}% "
        f"(drone {baseline['drone_recall'] * 100:.1f}%, "
        f"no_drone {baseline['no_drone_recall'] * 100:.1f}%), "
        f"max safety probe {baseline['max_probe_score'] * 100:.1f}%"
    )
    if safety_limit > SAFETY_FLOOR:
        print(
            f"Safety gate: max probe below {safety_limit * 100:.1f}% (the starting head's own "
            f"score; the {SAFETY_FLOOR * 100:.0f}% target is unreachable from here)\n"
        )
    else:
        print(f"Safety gate: every candidate must keep max probe below {safety_limit * 100:.1f}%\n")

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        running = 0.0
        for embeddings, labels, teacher in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(embeddings)
            supervised = loss_fn(logits, labels)
            distill = F.kl_div(
                F.log_softmax(logits / 2.0, dim=-1),
                F.softmax(teacher / 2.0, dim=-1),
                reduction="batchmean",
            ) * 4.0
            anchor_loss = sum(
                (parameter - anchor[name]).pow(2).mean()
                for name, parameter in classifier.named_parameters()
            )
            loss = (1 - DISTILL_WEIGHT) * supervised + DISTILL_WEIGHT * distill + ANCHOR_WEIGHT * anchor_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()) * len(labels)
        scheduler.step()

        current = evaluate_head(classifier, val_embeddings, val_labels, drone_id, probe_embeddings)
        safe = current["max_probe_score"] < safety_limit
        accuracy_improved = current["balanced_accuracy"] > best_metrics["balanced_accuracy"] + 0.002
        tied_but_safer = (
            current["balanced_accuracy"] >= best_metrics["balanced_accuracy"] - 0.002
            and current["max_probe_score"] < best_metrics["max_probe_score"] - 0.01
        )
        improved = safe and (accuracy_improved or tied_but_safer)
        if improved:
            best_metrics = current.copy()
            best_state = {k: v.detach().clone() for k, v in classifier.state_dict().items()}
            best_epoch = epoch
            stale = 0
        elif safe:
            stale += 1
        else:
            # Do not stop while the probe trend is still moving toward the
            # safety gate; there is no eligible candidate to be patient about.
            stale = 0
        print(
            f"epoch {epoch:2d}/{args.epochs} loss={running / len(train_labels):.4f} "
            f"balanced={current['balanced_accuracy'] * 100:5.1f}% "
            f"drone={current['drone_recall'] * 100:5.1f}% "
            f"no_drone={current['no_drone_recall'] * 100:5.1f}% "
            f"probe={current['max_probe_score'] * 100:5.1f}% "
            f"{'<- best' if improved else ('UNSAFE' if not safe else '')}"
        )
        if stale >= args.patience:
            print(f"Early stopping after {args.patience} epochs without a safe improvement.")
            break

    classifier.load_state_dict(best_state)
    model.classifier.load_state_dict(classifier.state_dict())
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    extractor.save_pretrained(output_dir)
    report = {
        "base_model": args.model,
        "clip_seconds": CLIP_SECONDS,
        "frames": int(model.config.max_length),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "baseline": baseline,
        "selected": best_metrics,
        "safety_limit": safety_limit,
        "train_windows": int(len(train_labels)),
        "validation_windows": int(len(val_labels)),
        "drone_split": {
            "kind": drone_split.split_kind,
            "train_files": drone_split.train_files,
            "val_files": drone_split.val_files,
        },
        "no_drone_split": {
            "kind": negative_split.split_kind,
            "train_files": negative_split.train_files,
            "val_files": negative_split.val_files,
        },
        "warning": (
            "The no_drone class has only one recording, so its validation split is not an independent session. "
            "Evaluate on new days/locations before deployment."
        ),
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print(f"Selected epoch: {best_epoch} ({'original head' if best_epoch == 0 else 'adapted head'})")
    print(f"Balanced accuracy: {baseline['balanced_accuracy'] * 100:.1f}% -> {best_metrics['balanced_accuracy'] * 100:.1f}%")
    print(f"Max safety probe:  {baseline['max_probe_score'] * 100:.1f}% -> {best_metrics['max_probe_score'] * 100:.1f}%")
    print(f"Saved model and report to: {output_dir}")
    print("IMPORTANT: one no-drone session cannot measure field accuracy. Collect independent test recordings.")


def _selfcheck() -> None:
    audio = np.arange(10_000, dtype=np.float32)
    chunks = sliding_windows(audio, 1_000, 500)
    assert len(chunks) == 19
    assert chunks[0][0] == 0 and chunks[-1][-1] == 9_999

    paths = [Path("a.wav"), Path("b.wav"), Path("c.wav")]
    durations = {paths[0]: 10, paths[1]: 20, paths[2]: 70}
    held = choose_group_holdout(paths, durations, 0.2)
    assert held == {paths[1]}

    # The same chooser groups sessions, not just files.
    sessions = {"morning": 300, "noon": 100, "dusk": 600}
    assert choose_group_holdout(sorted(sessions), sessions, 0.1) == {"noon"}

    signal = np.full(16_000, 0.1, dtype=np.float32)
    noise = np.ones(16_000, dtype=np.float32)
    mixed = mix_at_snr(signal, noise, 10.0)
    assert mixed.dtype == np.float32 and np.isfinite(mixed).all()
    assert len(synthetic_negatives(16_000, 16_000, 0, True)) > 10
    print("selfcheck ok")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="GPU embedding batch size")
    parser.add_argument("--frames", type=int, default=MODEL_FRAMES, help="spectrogram frames; must match inference")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.lr <= 0:
        parser.error("epochs, batch-size, patience, and lr must be positive")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.selfcheck:
        _selfcheck()
    else:
        train(arguments)
