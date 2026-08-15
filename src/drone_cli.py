r"""Interactive CLI for repeated drone detection with one persistent GPU model.

Usage:
    .venv\Scripts\python.exe src\drone_cli.py

Paste or drag an audio file into the terminal, then press Enter.  Enter `exit`
to unload the model and close the program.
"""

from __future__ import annotations

import argparse
import gc
import os
import queue
import shutil
import sys
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from scipy.signal import resample_poly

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
import evaluate as evaluation  # noqa: E402
import finetune_samid  # noqa: E402


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
EXIT_COMMANDS = {"exit", "quit", "q"}
MIC_COMMANDS = {"mic", "microphone", "listen"}
TRAIN_COMMANDS = {"train", "finetune", "fine-tune", "retrain"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAPTURE_DIR = PROJECT_ROOT / "captures"
# Long enough that a saved clip is usable as training AND evaluation data: an
# alert needs 3 windows, so anything under ~2s could never be scored as a file.
CAPTURE_SECONDS = 6.0
CANDIDATE_ROOT = PROJECT_ROOT / "models" / "candidates"
BASELINE_MODEL = PROJECT_ROOT / "models" / "baseline-v1"

# The meters and timeline are block-drawing characters.  A Windows console
# left on cp1252 raises UnicodeEncodeError mid-render, so pin UTF-8 first.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# highlight=False: rich's automatic number colouring picks apart strings like
# "12.0s" into a coloured "12." and a plain "0s", which reads as a rendering bug.
console = Console(highlight=False)
BLOCKS = "▁▂▃▄▅▆▇█"
ALERT_STYLE = "bold white on red"
CLEAR_STYLE = "bold green"


def meter(value: float, width: int = 24) -> str:
    """Horizontal bar for a 0..1 score."""
    filled = int(round(min(max(value, 0.0), 1.0) * width))
    return "█" * filled + "░" * (width - filled)


def sparkline(scores, threshold: float, width: int = 48) -> Text:
    """One row showing where in the recording the model reacted.

    Buckets take their maximum, not their mean: a detector must not average
    away a short event, which is exactly what it exists to catch.
    """
    values = np.asarray(scores, dtype=np.float32)
    if values.size == 0:
        return Text("")
    bar = Text()
    for bucket in np.array_split(values, min(width, values.size)):
        peak = float(bucket.max())
        glyph = BLOCKS[min(len(BLOCKS) - 1, int(peak * len(BLOCKS)))]
        bar.append(glyph, style="bold red" if peak >= threshold else "dim cyan")
    return bar


def verdict(detected: bool) -> Text:
    return Text(
        "  DRONE DETECTED  " if detected else "  NO DRONE  ",
        style=ALERT_STYLE if detected else CLEAR_STYLE,
    )


def clean_path(value: str) -> Path:
    """Accept ordinary, quoted, and PowerShell drag-and-drop paths."""
    value = (
        value.strip()
        .replace("\ufeff", "")
        .replace("\ufffe", "")
        .replace("\xef\xbb\xbf", "")
    )
    if value.startswith("& "):
        value = value[2:].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return Path(os.path.expandvars(value)).expanduser().resolve()


def resample_window(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample one live microphone window to the model's sample rate."""
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float32)
    ratio = Fraction(target_rate, source_rate).limit_denominator(1000)
    return resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)


def input_devices() -> list[tuple[int, dict]]:
    """Return PortAudio devices that have at least one input channel."""
    return [
        (index, dict(device))
        for index, device in enumerate(sd.query_devices())
        if int(device["max_input_channels"]) > 0
    ]


def device_name(device: dict) -> str:
    return " ".join(str(device["name"]).split())


class DroneDetectorSession:
    """Own one model for the lifetime of the interactive CLI session."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = require_cuda()
        self.extractor = None
        self.model = None
        self.drone_id = None
        self.sampling_rate = None
        self.window_size = None
        self.hop_size = None

    def load(self) -> None:
        started = time.perf_counter()
        dtype = torch.float32 if self.args.fp32 else torch.float16
        self.extractor, self.model = load_detector(
            self.args.model, self.device, self.args.frames, dtype
        )
        self.drone_id = drone_index(self.model.config.id2label)
        self.sampling_rate = int(self.extractor.sampling_rate)
        self.window_size = int(round(self.args.window_seconds * self.sampling_rate))
        self.hop_size = int(round(self.args.hop_seconds * self.sampling_rate))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        memory_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        config = self.model.config
        tokens = (
            (config.num_mel_bins - config.patch_size) // config.frequency_stride + 1
        ) * ((self.args.frames - config.patch_size) // config.time_stride + 1) + 2
        fast = self.args.frames < 1024 and not self.args.fp32

        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim", justify="right")
        table.add_column()
        table.add_row("model", str(self.args.model))
        table.add_row("gpu", f"{torch.cuda.get_device_name(0)}  ·  {memory_mb:.0f} MB  ·  loaded in {elapsed:.1f}s")
        table.add_row(
            "speed",
            Text.assemble(
                (f"{self.args.frames} frames", "bold"),
                f" · {tokens} tokens · {str(dtype).split('.')[-1]} · batch {self.args.batch_size}  ",
                ("FAST", "bold green") if fast else ("SLOW PATH", "bold yellow"),
            ),
        )
        console.print(Panel(table, title="[bold]SAMID drone detector[/]", border_style="cyan"))

    def close(self, quiet: bool = False) -> None:
        """Drop GPU references; process exit also guarantees driver cleanup."""
        if self.model is not None:
            self.model = None
        self.extractor = None
        self.drone_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not quiet:
            console.print("[dim]Model unloaded. GPU memory released.[/]")

    def _score_with_progress(self, chunks: list[np.ndarray]) -> list[float]:
        scores: list[float] = []
        starts = list(range(0, len(chunks), self.args.batch_size))
        columns = (
            TextColumn("[cyan]scanning"),
            BarColumn(bar_width=40, complete_style="cyan", finished_style="cyan"),
            TextColumn("{task.completed}/{task.total} windows"),
            TimeElapsedColumn(),
        )
        with Progress(*columns, console=console, transient=True) as progress:
            task = progress.add_task("", total=len(chunks))
            for start in starts:
                batch = chunks[start : start + self.args.batch_size]
                scores.extend(
                    score_chunks(
                        self.model,
                        self.extractor,
                        batch,
                        self.drone_id,
                        self.device,
                        self.sampling_rate,
                        self.args.batch_size,
                        self.args.silence_dbfs,
                    )
                )
                progress.advance(task, len(batch))
        return scores

    def analyze(self, path: Path) -> None:
        if not path.is_file():
            console.print(f"[bold red]File not found:[/] {path}\n")
            return
        if path.suffix.lower() not in AUDIO_EXTENSIONS:
            supported = ", ".join(sorted(AUDIO_EXTENSIONS))
            console.print(
                f"[bold red]Unsupported format[/] '{path.suffix}'. Supported: {supported}\n"
            )
            return

        try:
            started = time.perf_counter()
            audio, source_rate = load_audio(path, self.sampling_rate)
            duration = len(audio) / self.sampling_rate
            chunks = windows(audio, self.window_size, self.hop_size)
            console.print(
                f"\n[dim]{path.name} · {duration:.1f}s · {source_rate} Hz · {len(chunks)} windows[/]"
            )
            raw_scores = self._score_with_progress(chunks)
            filtered = smooth_scores(raw_scores, self.args.median_kernel)
            runs = positive_runs(filtered, self.args.threshold)
            required = min(self.args.consecutive, len(filtered))
            accepted = [(start, stop) for start, stop in runs if stop - start >= required]
            detected = bool(accepted)
            elapsed = time.perf_counter() - started
            peak, mean = float(np.max(filtered)), float(np.mean(filtered))

            scores = Table.grid(padding=(0, 2))
            scores.add_column(style="dim", justify="right")
            scores.add_column()
            scores.add_column(justify="right")
            for name, value in (("peak", peak), ("mean", mean)):
                style = "red" if value >= self.args.threshold else "cyan"
                scores.add_row(name, Text(meter(value), style=style), f"{value * 100:5.1f}%")

            timeline = Table.grid(padding=(0, 1))
            timeline.add_column(style="dim")
            timeline.add_column()
            timeline.add_column(style="dim")
            timeline.add_row("0s", sparkline(filtered, self.args.threshold), f"{duration:.0f}s")

            body = [verdict(detected), Text(""), scores, Text(""), timeline]

            if accepted:
                events = Table.grid(padding=(0, 2))
                events.add_column(style="dim", justify="right")
                events.add_column()
                for index, (start, stop) in enumerate(accepted, 1):
                    begin = start * self.args.hop_seconds
                    end = min(duration, (stop - 1) * self.args.hop_seconds + self.args.window_seconds)
                    top = float(np.max(filtered[start:stop])) * 100
                    events.add_row(f"{index}", f"{begin:.2f}s – {end:.2f}s   peak {top:.1f}%")
                body += [Text(""), Text(f"{len(accepted)} event(s)", style="dim"), events]

            body += [
                Text(""),
                Text(
                    f"{len(chunks)} windows in {elapsed:.2f}s · {duration / elapsed:.0f}x realtime",
                    style="dim",
                ),
            ]
            console.print(
                Panel(
                    Group(*body),
                    title=f"[bold]{path.name}[/]",
                    border_style="red" if detected else "green",
                    padding=(1, 2),
                )
            )
        except Exception as error:
            console.print(f"[bold red]Could not analyze[/] '{path}': {error}\n")

    # ---------------------------------------------------------------- train

    def _compare(self, candidate: Path) -> tuple[dict, dict, list]:
        """Score the candidate and the frozen baseline over the same manifest."""
        rows = evaluation.read_manifest(Path(self.args.manifest))
        results = {}
        for name, model_path in (("baseline", BASELINE_MODEL), ("candidate", candidate)):
            with Progress(
                TextColumn(f"[cyan]scoring {name}"),
                BarColumn(bar_width=32, complete_style="cyan", finished_style="cyan"),
                TextColumn("{task.completed}/{task.total} files"),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("", total=len(rows))
                results[name] = evaluation.score_manifest(
                    rows, str(model_path), self.device, self.args,
                    lambda *_: progress.advance(task),
                )
        summarise = evaluation.summarise
        return (
            summarise(results["baseline"], self.args.threshold, self.args),
            summarise(results["candidate"], self.args.threshold, self.args),
            [results["baseline"], results["candidate"]],
        )

    def retrain(self) -> None:
        """Rescan the data, fine-tune a candidate, compare it, offer to promote."""
        console.print("\n[bold cyan]1/4[/]  Rescanning [dim]Data/[/] and updating the manifest")
        try:
            evaluation.scan(PROJECT_ROOT / "Data", Path(self.args.manifest))
        except (OSError, ValueError, sf.SoundFileError) as error:
            console.print(
                f"[bold red]Dataset scan failed:[/] {error}\n"
                "[dim]The active model is still loaded and no training was started.[/]\n"
            )
            return
        rows = evaluation.read_manifest(Path(self.args.manifest))

        table = Table(box=None, pad_edge=False, header_style="dim")
        table.add_column("session", style="bold")
        table.add_column("label")
        table.add_column("files", justify="right", style="dim")
        table.add_column("minutes", justify="right", style="dim")
        for session in sorted({row["session_id"] for row in rows}):
            members = [row for row in rows if row["session_id"] == session]
            minutes = sum(float(row["seconds"]) for row in members) / 60.0
            table.add_row(
                session, members[0]["label"], str(len(members)), f"{minutes:.1f}"
            )
        console.print(Panel(table, title="[bold]data[/]", border_style="cyan"))

        placeholder = sorted({r["session_id"] for r in rows if r["session_id"].endswith("-unassigned")})
        if placeholder:
            console.print(
                f"[yellow]New files landed in placeholder session(s): {', '.join(placeholder)}.\n"
                f"Edit the session_id column in {self.args.manifest} so recordings from one\n"
                "occasion share an id — otherwise the split leaks and the result is not "
                "trustworthy.[/]"
            )
        if console.input("\nStart fine-tuning? [bold][y/N][/] ").strip().lower() not in {"y", "yes"}:
            console.print("[dim]Cancelled. Nothing changed.[/]\n")
            return

        candidate = CANDIDATE_ROOT / time.strftime("%Y%m%d-%H%M%S")
        console.print(
            f"\n[bold cyan]2/4[/]  Fine-tuning into [dim]{candidate.relative_to(PROJECT_ROOT)}[/]"
        )
        console.print("[dim]The model is unloaded from the GPU while training runs.[/]\n")
        self.close(quiet=True)
        try:
            finetune_samid.train(
                argparse.Namespace(
                    data_dir=str(PROJECT_ROOT / "Data"),
                    output_dir=str(candidate),
                    manifest=self.args.manifest,
                    # Starting from the active model means epoch 0 -- the
                    # trainer's own fallback -- is what you already run, so a
                    # candidate can only match or beat it, never regress.
                    model=self.args.base_model or str(self.args.model),
                    epochs=self.args.epochs,
                    batch_size=finetune_samid.BATCH_SIZE,
                    frames=self.args.frames,
                    lr=finetune_samid.LEARNING_RATE,
                    patience=finetune_samid.PATIENCE,
                    seed=self.args.seed,
                )
            )
        except (SystemExit, RuntimeError, ValueError) as error:
            console.print(f"\n[bold red]Training failed:[/] {error}")
            console.print("[dim]Reloading the previous model; nothing was replaced.[/]\n")
            self.load()
            return
        except KeyboardInterrupt:
            console.print("\n[yellow]Training interrupted. Nothing was replaced.[/]\n")
            self.load()
            return

        console.print("\n[bold cyan]3/4[/]  Scoring candidate against the frozen baseline")
        before, after, _ = self._compare(candidate)

        rows_out = (
            ("false alarms / hour", before["fa_per_hour"], after["fa_per_hour"], "lower"),
            ("false alarms", before["false_alerts"], after["false_alerts"], "lower"),
            ("drone files detected", before["detected"], after["detected"], "higher"),
            ("median time-to-detect", before["median_ttd"], after["median_ttd"], "lower"),
        )
        comparison = Table(box=None, pad_edge=False, header_style="dim")
        comparison.add_column("metric")
        comparison.add_column("baseline", justify="right")
        comparison.add_column("candidate", justify="right")
        better = 0
        for name, old, new, direction in rows_out:
            improved = (new < old) if direction == "lower" else (new > old)
            worse = (new > old) if direction == "lower" else (new < old)
            better += improved - worse
            style = "green" if improved else ("red" if worse else "dim")
            comparison.add_row(
                name,
                f"{old:.2f}" if isinstance(old, float) else str(old),
                Text(f"{new:.2f}" if isinstance(new, float) else str(new), style=style),
            )
        console.print(Panel(comparison, title="[bold]candidate vs baseline[/]", border_style="cyan"))

        if better < 0:
            console.print(
                "[red]The candidate is worse than the baseline on these metrics. "
                "Promoting it would degrade the detector.[/]"
            )
        elif better == 0:
            console.print(
                "[yellow]The candidate matches the baseline — no measurable gain.[/] "
                "These file-level metrics are saturated on the current data, so a genuine "
                "improvement can hide here. Check the epoch table above for the validation "
                "numbers the trainer actually optimised."
            )
        else:
            console.print("[green]The candidate beats the baseline.[/]")
        console.print(
            f"[dim]Candidate kept at {candidate.relative_to(PROJECT_ROOT)} either way.[/]"
        )

        console.print("\n[bold cyan]4/4[/]  Promote")
        answer = console.input(
            f"Replace [bold]{Path(self.args.model).name}[/] with this candidate? [bold][y/N][/] "
        ).strip().lower()
        if answer in {"y", "yes"}:
            target = Path(self.args.model)
            if target.is_dir():
                shutil.rmtree(target)
            shutil.copytree(candidate, target)
            console.print(f"[green]Promoted.[/] {target.name} now holds the new model.\n")
        else:
            console.print("[dim]Not promoted. The previous model is still active.[/]\n")
        self.load()

    # ----------------------------------------------------------------- mic

    def _capture(self, blocks, rate: int, score: float) -> Path | None:
        """Write the audio that triggered an alert so it can be reviewed.

        The model is already at ceiling on its own validation data, so anything
        that still false-alarms is by definition a sound the dataset does not
        contain.  Saving it is the only way it ever becomes trainable.
        """
        if not self.args.capture or not blocks:
            return None
        try:
            CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
            path = CAPTURE_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{int(score * 100):03d}.wav"
            sf.write(path, np.concatenate(list(blocks)), rate)
            return path
        except (OSError, ValueError) as error:
            console.print(f"[yellow]   could not save capture: {error}[/]")
            return None

    def choose_microphone(self, requested: str | None = None) -> int | None:
        """List input devices and resolve an optional/prompted device index."""
        try:
            devices = input_devices()
        except sd.PortAudioError as error:
            print(f"Could not query microphone devices: {error}\n")
            return None
        if not devices:
            print("No microphone input devices were found.\n")
            return None

        default_input = sd.default.device[0]
        table = Table(box=None, pad_edge=False, header_style="dim")
        table.add_column("#", style="bold cyan", justify="right")
        table.add_column("device")
        table.add_column("channels", justify="right", style="dim")
        table.add_column("rate", justify="right", style="dim")
        for index, device in devices:
            rate = int(round(float(device["default_samplerate"])))
            name = device_name(device)
            table.add_row(
                str(index),
                Text(name, style="bold") if index == default_input else name,
                str(int(device["max_input_channels"])),
                f"{rate} Hz",
            )
        console.print(Panel(table, title="[bold]microphone inputs[/]", border_style="cyan"))

        choice = requested
        if choice is None:
            try:
                choice = input(f"Select microphone [{default_input}]: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nMicrophone selection cancelled.\n")
                return None
        if not choice:
            choice = str(default_input)
        try:
            selected = int(choice)
        except ValueError:
            print(f"Invalid microphone index: {choice}\n")
            return None
        valid_indices = {index for index, _ in devices}
        if selected not in valid_indices:
            print(f"Device {selected} is not an available microphone input.\n")
            return None
        return selected

    def microphone_rate(self, device_index: int) -> int:
        """Prefer direct 16 kHz input and fall back to the device native rate."""
        try:
            sd.check_input_settings(
                device=device_index,
                channels=1,
                dtype="float32",
                samplerate=self.sampling_rate,
            )
            return self.sampling_rate
        except sd.PortAudioError:
            device = sd.query_devices(device_index, "input")
            native_rate = int(round(float(device["default_samplerate"])))
            sd.check_input_settings(
                device=device_index,
                channels=1,
                dtype="float32",
                samplerate=native_rate,
            )
            return native_rate

    def monitor_microphone(self, requested_device: str | None = None) -> None:
        """Continuously classify rolling microphone audio until Ctrl+C."""
        device_index = self.choose_microphone(requested_device)
        if device_index is None:
            return
        try:
            capture_rate = self.microphone_rate(device_index)
            device = dict(sd.query_devices(device_index, "input"))
        except (sd.PortAudioError, ValueError) as error:
            print(f"Cannot open that microphone: {error}\n")
            return

        raw_window_size = int(round(self.args.window_seconds * capture_rate))
        raw_hop_size = int(round(self.args.hop_seconds * capture_rate))
        block_size = max(1, int(round(capture_rate * 0.1)))
        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        dropped_blocks = 0

        def callback(indata, frames, timing, status):
            del frames, timing
            nonlocal dropped_blocks
            if status:
                # Status text is printed by the main loop to keep this real-time
                # callback free from terminal I/O.
                dropped_blocks += 1
            mono = np.asarray(indata, dtype=np.float32).mean(axis=1).copy()
            try:
                audio_queue.put_nowait(mono)
            except queue.Full:
                dropped_blocks += 1

        score_history: deque[float] = deque(maxlen=max(1, self.args.median_kernel))
        trend: deque[float] = deque(maxlen=48)
        # Rolling raw audio so an alert can be written to disk after the fact.
        # A false alarm you cannot replay is a false alarm you cannot fix.
        recent: deque[np.ndarray] = deque(maxlen=max(1, int(CAPTURE_SECONDS / 0.1)))
        positive_count = 0
        detection_active = False
        window_count = 0
        alert_count = 0
        stream_buffer = np.empty(0, dtype=np.float32)
        console.print(
            Panel(
                f"[bold]{device_name(device)}[/]\n"
                f"[dim]{capture_rate} Hz → {self.sampling_rate} Hz · "
                f"{self.args.window_seconds:.1f}s window / {self.args.hop_seconds:.1f}s hop · "
                f"{self.args.consecutive} consecutive to alert[/]\n"
                "[dim]Ctrl+C stops listening and keeps the model loaded.[/]",
                title="[bold]listening[/]",
                border_style="cyan",
            )
        )

        def live_view(raw: float, smoothed: float) -> Panel:
            if detection_active:
                state, style = verdict(True), "red"
            elif positive_count:
                state = Text(f"  possible drone {positive_count}/{self.args.consecutive}  ", style="bold black on yellow")
                style = "yellow"
            else:
                state, style = verdict(False), "green"
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="dim", justify="right")
            grid.add_column()
            grid.add_column(justify="right")
            grid.add_row("", state, "")
            grid.add_row("raw", Text(meter(raw), style=style), f"{raw * 100:5.1f}%")
            grid.add_row("smooth", Text(meter(smoothed), style=style), f"{smoothed * 100:5.1f}%")
            grid.add_row("recent", sparkline(list(trend), self.args.threshold, width=24), "")
            grid.add_row(
                "",
                Text(
                    f"{time.strftime('%H:%M:%S')} · {window_count} windows · {alert_count} alerts",
                    style="dim",
                ),
                "",
            )
            return Panel(grid, border_style=style, padding=(0, 1))

        try:
            with sd.InputStream(
                device=device_index,
                channels=1,
                samplerate=capture_rate,
                dtype="float32",
                blocksize=block_size,
                latency="low",
                callback=callback,
            ), Live(live_view(0.0, 0.0), console=console, refresh_per_second=8) as live:
                while True:
                    try:
                        block = audio_queue.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    stream_buffer = np.concatenate((stream_buffer, block))
                    recent.append(block)
                    while len(stream_buffer) >= raw_window_size:
                        raw_window = stream_buffer[:raw_window_size]
                        stream_buffer = stream_buffer[raw_hop_size:]
                        model_window = resample_window(
                            raw_window, capture_rate, self.sampling_rate
                        )
                        score = score_chunks(
                            self.model,
                            self.extractor,
                            [model_window],
                            self.drone_id,
                            self.device,
                            self.sampling_rate,
                            1,
                            self.args.silence_dbfs,
                        )[0]
                        score_history.append(score)
                        trend.append(score)
                        window_count += 1
                        smoothed = float(np.median(score_history))
                        if smoothed >= self.args.threshold:
                            positive_count += 1
                        else:
                            positive_count = 0

                        now_detected = positive_count >= self.args.consecutive
                        # Alert transitions stay in the scrollback as a record;
                        # only the rolling status is redrawn in place.
                        if now_detected and not detection_active:
                            alert_count += 1
                            console.print(
                                f"[bold red]▲ {time.strftime('%H:%M:%S')}  DRONE ALERT "
                                f"started[/]  [dim]smooth {smoothed * 100:.1f}%[/]"
                            )
                            saved = self._capture(recent, capture_rate, smoothed)
                            if saved:
                                console.print(f"[dim]   saved {saved.name} — review it later[/]")
                        elif detection_active and not now_detected:
                            console.print(
                                f"[green]▼ {time.strftime('%H:%M:%S')}  alert ended[/]"
                            )
                        detection_active = now_detected
                        live.update(live_view(score, smoothed))
        except KeyboardInterrupt:
            console.print("\n[yellow]Microphone monitoring stopped.[/]")
        except sd.PortAudioError as error:
            console.print(f"\n[bold red]Microphone stream error:[/] {error}")
        finally:
            if dropped_blocks:
                console.print(f"[yellow]Audio stream dropped {dropped_blocks} block(s).[/]")
            console.print(
                f"[dim]{window_count} windows · {alert_count} alert(s). "
                "Back to file mode; model still loaded.[/]"
            )
            if alert_count and self.args.capture:
                console.print(
                    f"[cyan]{alert_count} clip(s) in captures\\.[/] Listen to them: move any that "
                    "are [bold]not[/] a drone into [bold]Data\\NoDrone\\[/], then run "
                    "[bold]train[/].\n"
                )
            else:
                console.print("")


def list_captures() -> None:
    """Show alert clips waiting to be triaged into training data."""
    clips = sorted(CAPTURE_DIR.glob("*.wav")) if CAPTURE_DIR.is_dir() else []
    if not clips:
        console.print(
            "[dim]No captures yet. Run [bold]mic[/bold]; every live alert saves the audio "
            "that caused it.[/]\n"
        )
        return
    table = Table(box=None, pad_edge=False, header_style="dim")
    table.add_column("clip", style="bold")
    table.add_column("score", justify="right")
    table.add_column("seconds", justify="right", style="dim")
    for clip in clips:
        score = clip.stem.rsplit("_", 1)[-1]
        table.add_row(clip.name, f"{score}%" if score.isdigit() else "?", f"{sf.info(clip).duration:.1f}")
    console.print(Panel(table, title=f"[bold]{len(clips)} capture(s)[/]", border_style="cyan"))
    console.print(
        f"[dim]{CAPTURE_DIR}[/]\nListen to each one. Anything that is [bold]not[/] a drone goes "
        "into [bold]Data\\NoDrone\\[/], then run [bold]train[/].\n"
    )


def print_help() -> None:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="bold cyan", justify="left")
    table.add_column()
    for command, description in (
        ("<audio path>", "Analyze WAV, FLAC, OGG, AIFF or AIF — drag and drop works"),
        ("mic", "Pick a microphone and start live detection"),
        ("mic <index>", "Start live detection on a specific device"),
        ("train", "Re-fine-tune on everything in Data/, then compare and promote"),
        ("captures", "List saved alert clips awaiting review"),
        ("help", "Show this message"),
        ("exit", "Unload the model and close"),
    ):
        table.add_row(command, description)
    console.print(Panel(table, title="[bold]commands[/]", border_style="dim", padding=(1, 2)))


def run_cli(args: argparse.Namespace) -> None:
    session = DroneDetectorSession(args)
    try:
        with console.status("[cyan]loading model onto the GPU...", spinner="dots"):
            session.load()
        print_help()
        while True:
            try:
                value = console.input("[bold cyan]audio>[/] ").strip()
            except EOFError:
                console.print("[dim]End of input. Closing...[/]")
                break
            if not value:
                continue
            if value.lower() in EXIT_COMMANDS:
                console.print("[dim]Closing...[/]")
                break
            if value.lower() in {"help", "?"}:
                print_help()
                continue
            command = value.split(maxsplit=1)
            if command[0].lower() in MIC_COMMANDS:
                requested_device = command[1].strip() if len(command) == 2 else None
                session.monitor_microphone(requested_device)
                continue
            if command[0].lower() in TRAIN_COMMANDS:
                session.retrain()
                continue
            if command[0].lower() in {"captures", "capture"}:
                list_captures()
                continue
            session.analyze(clean_path(value))
    except KeyboardInterrupt:
        console.print("\n[dim]Ctrl+C received. Closing...[/]")
    finally:
        session.close()


def _selfcheck() -> None:
    assert clean_path('"C:\\Audio Files\\test.wav"').name == "test.wav"
    assert clean_path("& 'C:\\Audio Files\\test.wav'").name == "test.wav"
    assert clean_path("\ufeffC:\\Audio Files\\test.wav").name == "test.wav"
    assert clean_path("C:\\\ufeffAudio Files\\test.wav").name == "test.wav"
    assert clean_path("\xef\xbb\xbfData\\test.wav").name == "test.wav"
    assert EXIT_COMMANDS == {"exit", "quit", "q"}
    assert MIC_COMMANDS == {"mic", "microphone", "listen"}
    assert "train" in TRAIN_COMMANDS and not TRAIN_COMMANDS & MIC_COMMANDS
    # `train` must not be mistaken for a file path by the dispatcher.
    assert "train".split(maxsplit=1)[0].lower() in TRAIN_COMMANDS
    assert ".wav" in AUDIO_EXTENSIONS and ".mp3" not in AUDIO_EXTENSIONS
    source = np.arange(48_000, dtype=np.float32)
    converted = resample_window(source, 48_000, 16_000)
    assert converted.dtype == np.float32 and len(converted) == 16_000

    assert meter(0.0, 10) == "░" * 10
    assert meter(1.0, 10) == "█" * 10
    assert meter(0.5, 10) == "█" * 5 + "░" * 5
    assert meter(2.0, 4) == "████" and meter(-1.0, 4) == "░░░░"

    # Buckets take their max, so one hot window survives compression.
    assert len(sparkline([0.0] * 100, 0.5, width=10).plain) == 10
    assert len(sparkline([0.1, 0.2, 0.3], 0.5, width=10).plain) == 3
    assert sparkline([], 0.5).plain == ""
    assert sparkline([0.0], 0.5).plain == BLOCKS[0]
    assert sparkline([1.0], 0.5).plain == BLOCKS[-1]
    spiky = sparkline([0.0] * 49 + [1.0], 0.5, width=2).plain
    assert spiky[-1] == BLOCKS[-1], "a single loud window must not be averaged away"
    print("selfcheck ok")


def parse_args() -> argparse.Namespace:
    default_model = str(FINETUNED_MODEL) if FINETUNED_MODEL.is_dir() else BASE_MODEL
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--manifest", default=str(evaluation.DEFAULT_MANIFEST))
    parser.add_argument(
        "--base-model", default=None,
        help="checkpoint `train` fine-tunes from (default: the active model, so a "
             "candidate can never start out worse than what you already have)",
    )
    parser.add_argument("--epochs", type=int, default=finetune_samid.EPOCHS)
    parser.add_argument("--seed", type=int, default=finetune_samid.SEED)
    parser.add_argument(
        "--no-capture", dest="capture", action="store_false",
        help="do not save the audio behind each live alert to captures/",
    )
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if args.window_seconds <= 0 or args.hop_seconds <= 0:
        parser.error("window and hop durations must be positive")
    if args.median_kernel < 1 or args.consecutive < 1 or args.batch_size < 1:
        parser.error("median-kernel, consecutive, and batch-size must be positive")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.selfcheck:
        _selfcheck()
    else:
        run_cli(arguments)
