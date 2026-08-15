r"""Score a drone detector against a session-labelled manifest.

Balanced accuracy over windows cannot judge a detector: it ignores how often
the thing screams at an empty sky.  This reports what a deployed system is
actually judged by -- false alarms per hour, detection rate, and time to
detect -- always broken down by recording session, never pooled.

A *session* is one recording occasion: same day, same place, same microphone,
same drone.  Windows from one session are not independent samples of the
world, so a model evaluated on the session it trained on tells you nothing.

Usage:
    .venv\Scripts\python.exe src\evaluate.py --scan     # build/update the manifest
    .venv\Scripts\python.exe src\evaluate.py            # score the default model
    .venv\Scripts\python.exe src\evaluate.py --model models\baseline-v1
    .venv\Scripts\python.exe src\evaluate.py --selfcheck
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrained_samid_detector import (  # noqa: E402
    BASE_MODEL,
    BATCH_SIZE,
    CONSECUTIVE_WINDOWS,
    DRONE_THRESHOLD,
    FINETUNED_MODEL,
    HOP_SECONDS,
    MEDIAN_KERNEL,
    MODEL_FRAMES,
    SILENCE_DBFS,
    WINDOW_SECONDS,
    drone_index,
    load_audio,
    load_detector,
    positive_runs,
    require_cuda,
    score_chunks,
    smooth_scores,
    windows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "eval" / "manifest.csv"
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data"
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".aiff", ".aif")
FIELDS = ("path", "label", "session_id", "seconds", "sha256")
LABEL_BY_FOLDER = {"drone": "drone", "nodrone": "no_drone", "no_drone": "no_drone"}
SWEEP = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------

def derive_session(path: Path, label: str) -> str:
    """Infer a recording session from known dataset filename conventions.

    Grouping too coarsely only costs statistical power.  Grouping too finely
    splits one recording across train and test, which silently inflates every
    number downstream -- so when in doubt this groups generously.
    """
    stem = path.stem
    # ESC-50 style {fold}-{freesound_clip}-{take}-{target}: every take is a
    # segment cut from ONE source recording, so the clip id is the session.
    esc = re.match(r"^(\d+)-(\d+)-([A-Z])-(\d+)", stem)
    if esc:
        return f"esc-{esc.group(2)}"
    # DroneAudioDataset {capture}-{drone}_{segment}_ , e.g. B_S2_D1_068-bebop_003_
    # The trailing _NNN on the capture is a clip counter within one session.
    drone = re.match(r"^(.*?)-(bebop|membo)_\d+_?$", stem)
    if drone:
        return f"{drone.group(2)}-{re.sub(r'_\d+$', '', drone.group(1))}"
    extra = re.match(r"^(extra_membo_D\d+)_\d+$", stem)
    if extra:
        return f"membo-{extra.group(1)}"
    # Live captures: {date}-{time}_{score}.  Everything caught in one day comes
    # from one place and one microphone, so it is one session.
    capture = re.match(r"^(\d{8})-\d{6}_\d+$", stem)
    if capture:
        return f"{'drone' if label == 'drone' else 'nodrone'}-capture-{capture.group(1)}"
    return f"{label}-unassigned"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        sys.exit(f"ERROR: no manifest at {path}. Run with --scan first.")
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        sys.exit(f"ERROR: manifest is empty: {path}")
    return rows


def scan(data_dir: Path, manifest_path: Path) -> None:
    """Rebuild the manifest, preserving any session_id already assigned by hand."""
    previous = {}
    if manifest_path.is_file():
        previous = {row["path"]: row for row in read_manifest(manifest_path)}

    rows, skipped = [], []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
            continue
        label = LABEL_BY_FOLDER.get(path.parent.name.lower())
        if label is None:
            skipped.append((path, "unknown label folder"))
            continue
        try:
            info = sf.info(path)
        except (sf.SoundFileError, OSError, ValueError) as error:
            skipped.append((path, f"unreadable audio: {error}"))
            continue
        if info.frames <= 0 or info.samplerate <= 0:
            skipped.append(
                (path, f"invalid audio metadata: frames={info.frames}, rate={info.samplerate}")
            )
            continue
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        old = previous.get(relative)
        # Keep a session someone assigned by hand; re-derive placeholders so a
        # rescan can upgrade files that landed before a rule existed for them.
        assigned = old and not old["session_id"].endswith("-unassigned")
        rows.append(
            {
                "path": relative,
                "label": label,
                "session_id": old["session_id"] if assigned else derive_session(path, label),
                "seconds": f"{info.duration:.1f}",
                "sha256": sha256_of(path),
            }
        )

    if not rows:
        sys.exit(f"ERROR: no labelled audio under {data_dir} (expected Drone/ and NoDrone/)")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    for path, reason in skipped:
        print(f"  skipped ({reason}): {path}")
    changed = [r["path"] for r in rows if r["path"] in previous and previous[r["path"]]["sha256"] != r["sha256"]]
    added = [r["path"] for r in rows if r["path"] not in previous]
    print(f"Wrote {len(rows)} rows to {manifest_path}")
    for path in added:
        print(f"  + new:     {path}")
    for path in changed:
        print(f"  ! CHANGED: {path}   (contents differ from the recorded hash)")

    unassigned = sorted({r["session_id"] for r in rows if r["session_id"].endswith("-unassigned")})
    if unassigned:
        print(
            f"\nWARNING: {len(unassigned)} placeholder session(s): {', '.join(unassigned)}\n"
            "Edit the session_id column before trusting any result. Files sharing a\n"
            "session_id are treated as one recording occasion and must never be split\n"
            "across train and test."
        )


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC. Ties matter here -- the silence gate emits exact zeros."""
    positive = labels == 1
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    if not n_positive or not n_negative:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def alert_runs(raw: list[float], threshold: float, kernel: int, consecutive: int) -> list[tuple[int, int]]:
    """Runs that production would call an alert: smoothed, then N consecutive.

    Unlike the CLI this does not shrink the requirement for short files -- a
    clip too short to sustain N windows should not be able to raise an alarm.
    """
    filtered = smooth_scores(raw, kernel)
    return [(start, stop) for start, stop in positive_runs(filtered, threshold) if stop - start >= consecutive]


def rule_of_three(hours: float) -> float:
    """95% upper bound on a rate after observing zero events."""
    return 3.0 / hours if hours > 0 else float("inf")


def summarise(scored: list[tuple[dict, list[float], float]], threshold: float, args) -> dict:
    """Collapse per-file scores into the numbers a deployment is judged by.

    Clips too short to sustain `consecutive` windows cannot raise an alert by
    construction.  Counting them as missed detections, or their duration as
    quiet negative airtime, would not be a measurement -- so they are excluded
    from the event-level numbers.  They still count toward window-level AUC.
    """
    usable = [item for item in scored if len(item[1]) >= args.consecutive]
    skipped = len(scored) - len(usable)
    negative_hours = sum(sec for row, _, sec in usable if row["label"] == "no_drone") / 3600.0
    false_alerts = sum(
        len(alert_runs(raw, threshold, args.median_kernel, args.consecutive))
        for row, raw, _ in usable
        if row["label"] == "no_drone"
    )
    drone_files = [(row, raw) for row, raw, _ in usable if row["label"] == "drone"]
    detected, latencies = 0, []
    for _, raw in drone_files:
        runs = alert_runs(raw, threshold, args.median_kernel, args.consecutive)
        if runs:
            detected += 1
            latencies.append(runs[0][0] * args.hop_seconds + args.window_seconds)
    return {
        "threshold": threshold,
        "negative_hours": negative_hours,
        "false_alerts": false_alerts,
        "fa_per_hour": false_alerts / negative_hours if negative_hours else float("nan"),
        "fa_upper_bound": rule_of_three(negative_hours) if false_alerts == 0 else float("nan"),
        "detected": detected,
        "drone_files": len(drone_files),
        "median_ttd": float(np.median(latencies)) if latencies else float("nan"),
        "skipped_short": skipped,
    }


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def score_manifest(rows, model_path, device, args, progress=None):
    """Run one model over every file in the manifest.

    Returns [(row, raw_window_scores, seconds)].  The model is released before
    returning so two models can be compared back to back on one GPU.
    """
    dtype = torch.float32 if args.fp32 else torch.float16
    extractor, model = load_detector(model_path, device, args.frames, dtype)
    drone_id = drone_index(model.config.id2label)
    rate = int(extractor.sampling_rate)
    size = int(round(args.window_seconds * rate))
    hop = int(round(args.hop_seconds * rate))

    scored: list[tuple[dict, list[float], float]] = []
    try:
        for index, row in enumerate(rows, 1):
            path = PROJECT_ROOT / row["path"]
            if not path.is_file():
                raise FileNotFoundError(f"manifest lists a missing file: {path}")
            audio, _ = load_audio(path, rate)
            chunks = windows(audio, size, hop)
            raw = score_chunks(
                model, extractor, chunks, drone_id, device, rate, args.batch_size, args.silence_dbfs
            )
            scored.append((row, raw, len(audio) / rate))
            if progress is not None:
                progress(index, len(rows), row, len(chunks))
    finally:
        del model
        torch.cuda.empty_cache()
    return scored


def evaluate(args: argparse.Namespace) -> None:
    rows = read_manifest(Path(args.manifest))
    device = require_cuda()

    print("=" * 72)
    print(" DETECTOR EVALUATION")
    print("=" * 72)
    dtype = torch.float32 if args.fp32 else torch.float16
    print(f"Model:    {args.model}")
    print(f"Manifest: {args.manifest}  ({len(rows)} files)")
    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"Speed:    {args.frames} frames, {str(dtype).split('.')[-1]}, batch {args.batch_size}\n")

    def show(index, total, row, window_count):
        print(f"  [{index}/{total}] {row['path']}  ({row['seconds']}s, {window_count} windows)", flush=True)

    started = time.perf_counter()
    try:
        scored = score_manifest(rows, args.model, device, args, show)
    except FileNotFoundError as error:
        sys.exit(f"ERROR: {error}")
    elapsed = time.perf_counter() - started
    total_windows = sum(len(raw) for _, raw, _ in scored)
    total_seconds = sum(sec for _, _, sec in scored)
    print(
        f"\nScored {total_windows} windows in {elapsed:.1f}s "
        f"({elapsed / total_windows * 1000:.1f} ms/window, "
        f"{total_seconds / elapsed:.0f}x realtime)"
    )

    # --- window-level, threshold-free -------------------------------------
    all_scores = np.concatenate([np.asarray(raw, dtype=np.float64) for _, raw, _ in scored])
    all_labels = np.concatenate(
        [np.full(len(raw), 1 if row["label"] == "drone" else 0) for row, raw, _ in scored]
    )
    auc = roc_auc(all_scores, all_labels)

    # --- per session ------------------------------------------------------
    print("\n" + "-" * 72)
    print("PER SESSION")
    print("-" * 72)
    print(f"{'session':<24}{'label':<10}{'files':>6}{'minutes':>9}{'alerts':>8}{'detected':>10}")
    sessions = sorted({row["session_id"] for row, _, _ in scored})
    short_only = []
    for session in sessions:
        members = [(row, raw, sec) for row, raw, sec in scored if row["session_id"] == session]
        label = members[0][0]["label"]
        minutes = sum(sec for _, _, sec in members) / 60.0
        usable = [item for item in members if len(item[1]) >= args.consecutive]
        if not usable:
            # Every clip here is too short to alert; listing hundreds of them as
            # "0 detected" would read as failure rather than as arithmetic.
            short_only.append((session, label, len(members), minutes))
            continue
        runs = [alert_runs(raw, args.threshold, args.median_kernel, args.consecutive) for _, raw, _ in usable]
        detected = f"{sum(bool(r) for r in runs)}/{len(usable)}"
        print(
            f"{session:<24}{label:<10}{len(members):>6}{minutes:>9.1f}"
            f"{sum(len(r) for r in runs):>8}{detected:>10}"
        )
    if short_only:
        for label in ("drone", "no_drone"):
            group = [item for item in short_only if item[1] == label]
            if group:
                print(
                    f"{'(' + str(len(group)) + ' short sessions)':<24}{label:<10}"
                    f"{sum(item[2] for item in group):>6}{sum(item[3] for item in group):>9.1f}"
                    f"{'-':>8}{'n/a':>10}"
                )

    if len(sessions) < 4:
        print(
            f"\nNOTE: only {len(sessions)} session(s) present. Per-session numbers cannot\n"
            "      show whether the model generalises across recording conditions."
        )

    # --- headline ---------------------------------------------------------
    head = summarise(scored, args.threshold, args)
    print("\n" + "-" * 72)
    print(f"SUMMARY at threshold {args.threshold:.2f}")
    print("-" * 72)
    print(f"  window ROC AUC          : {auc:.4f}   (all {len(all_scores)} windows)")
    if head["skipped_short"]:
        print(
            f"  event metrics exclude   : {head['skipped_short']} clip(s) shorter than "
            f"{args.consecutive} windows -- they cannot alert by construction"
        )
    print(f"  negative audio          : {head['negative_hours']:.3f} h")
    print(f"  false alarms            : {head['false_alerts']}")
    if head["false_alerts"] == 0:
        print(f"  false alarms / hour     : 0.00  (95% upper bound {head['fa_upper_bound']:.1f}/h)")
        needed = 3.0 / 1.0
        print(
            f"                            zero events in {head['negative_hours']:.3f} h cannot\n"
            f"                            demonstrate <=1/h; that needs >={needed:.0f} h of negatives"
        )
    else:
        print(f"  false alarms / hour     : {head['fa_per_hour']:.2f}")
    print(f"  drone files detected    : {head['detected']}/{head['drone_files']}")
    print(f"  median time-to-detect   : {head['median_ttd']:.1f} s")

    # --- sweep ------------------------------------------------------------
    print("\n" + "-" * 72)
    print("THRESHOLD SWEEP  (pick an operating point here in Phase 4)")
    print("-" * 72)
    print(f"{'thr':>6}{'FA/h':>10}{'alarms':>9}{'detected':>11}{'ttd (s)':>10}")
    for threshold in SWEEP:
        point = summarise(scored, threshold, args)
        rate_text = "0.00*" if point["false_alerts"] == 0 else f"{point['fa_per_hour']:.2f}"
        ttd = "  --" if np.isnan(point["median_ttd"]) else f"{point['median_ttd']:.1f}"
        print(
            f"{threshold:>6.2f}{rate_text:>10}{point['false_alerts']:>9}"
            f"{point['detected']:>7}/{point['drone_files']:<3}{ttd:>10}"
        )
    print("\n* zero observed alarms -- the true rate is not zero, only unmeasured.")
    print("=" * 72)


# --------------------------------------------------------------------------

def _selfcheck() -> None:
    # AUC: perfectly separated, inverted, and a tie-heavy case.
    assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 0, 1, 1])) == 0.5
    assert np.isnan(roc_auc(np.array([0.1, 0.2]), np.array([1, 1])))

    # Three consecutive windows over threshold is an alert; two is not.
    assert alert_runs([0.9, 0.9, 0.9, 0.9, 0.9], 0.5, 1, 3) == [(0, 5)]
    assert alert_runs([0.1, 0.9, 0.9, 0.1, 0.1], 0.5, 1, 3) == []
    assert alert_runs([0.0] * 6, 0.5, 1, 3) == []
    # A file shorter than the requirement can never alarm.
    assert alert_runs([0.9, 0.9], 0.5, 1, 3) == []

    # Zero events in 0.177 h cannot rule out ~17/h.
    assert abs(rule_of_three(0.177) - 16.95) < 0.05
    assert rule_of_three(3.0) == 1.0
    assert rule_of_three(0.0) == float("inf")

    assert LABEL_BY_FOLDER["nodrone"] == "no_drone"

    # Every take of one ESC source clip must land in the same session, or the
    # split tears one recording in half.
    assert derive_session(Path("1-51805-A-330.wav"), "no_drone") == "esc-51805"
    assert derive_session(Path("1-51805-G-330.wav"), "no_drone") == "esc-51805"
    assert derive_session(Path("2-9841-A-132.wav"), "no_drone") == "esc-9841"
    # Drone captures group by rig and session, not by clip counter.
    assert derive_session(Path("B_S2_D1_068-bebop_003_.wav"), "drone") == "bebop-B_S2_D1"
    assert derive_session(Path("B_S2_D1_128-bebop_000_.wav"), "drone") == "bebop-B_S2_D1"
    assert derive_session(Path("mixed_10-bebop_002_.wav"), "drone") == "bebop-mixed"
    assert derive_session(Path("mixed_membo_15-membo_004_.wav"), "drone") == "membo-mixed_membo"
    assert derive_session(Path("Membo_0_011-membo_000_.wav"), "drone") == "membo-Membo_0"
    assert derive_session(Path("Membo_1_003-membo_002_.wav"), "drone") == "membo-Membo_1"
    assert derive_session(Path("extra_membo_D2_045.wav"), "drone") == "membo-extra_membo_D2"
    assert derive_session(Path("audiox.wav"), "drone") == "drone-unassigned"
    assert derive_session(Path("20260812-061244_070.wav"), "no_drone") == "nodrone-capture-20260812"
    assert derive_session(Path("20260812-143012_081.wav"), "no_drone") == "nodrone-capture-20260812"
    assert derive_session(Path("20260813-061244_070.wav"), "no_drone") == "nodrone-capture-20260813"

    # A clip too short to sustain an alert must not count as a missed detection.
    class _A:
        consecutive, median_kernel = 3, 5
    short = [({"label": "drone"}, [0.9], 1.0), ({"label": "no_drone"}, [0.9], 1.0)]
    result = summarise(short, 0.5, _A())
    assert result["skipped_short"] == 2
    assert result["drone_files"] == 0 and result["negative_hours"] == 0.0
    print("selfcheck ok")


def parse_args() -> argparse.Namespace:
    default_model = str(FINETUNED_MODEL) if FINETUNED_MODEL.is_dir() else BASE_MODEL
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan", action="store_true", help="rebuild the manifest from --data-dir")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--threshold", type=float, default=DRONE_THRESHOLD)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--hop-seconds", type=float, default=HOP_SECONDS)
    parser.add_argument("--median-kernel", type=int, default=MEDIAN_KERNEL)
    parser.add_argument("--consecutive", type=int, default=CONSECUTIVE_WINDOWS)
    parser.add_argument("--silence-dbfs", type=float, default=SILENCE_DBFS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--frames", type=int, default=MODEL_FRAMES)
    parser.add_argument("--fp32", action="store_true", help="disable fp16 inference")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if args.median_kernel < 1 or args.consecutive < 1 or args.batch_size < 1:
        parser.error("median-kernel, consecutive, and batch-size must be positive")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.selfcheck:
        _selfcheck()
    elif arguments.scan:
        scan(Path(arguments.data_dir).resolve(), Path(arguments.manifest))
    else:
        evaluate(arguments)
