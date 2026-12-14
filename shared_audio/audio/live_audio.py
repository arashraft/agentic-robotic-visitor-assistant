"""Select PulseAudio devices, detect utterance boundaries and record PCM audio."""

from __future__ import annotations

import math
import os
import subprocess
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from config.settings import get, project_path


def _pactl_lines(kind: str) -> list[tuple[str, str]]:
    if kind == "source":
        cmd = ["pactl", "list", "short", "sources"]
    elif kind == "sink":
        cmd = ["pactl", "list", "short", "sinks"]
    else:
        raise ValueError(kind)
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = []
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            name = parts[1]
            # Never auto-select a monitor source as the human microphone.
            if kind == "source" and name.endswith(".monitor"):
                continue
            out.append((parts[0], name))
    return out


def choose_pulse_device(kind: str, configured: str | None = None) -> str:
    if configured and configured != "auto":
        return configured
    devices = _pactl_lines(kind)
    keywords = get(
        f"audio.preferred_{'capture' if kind == 'source' else 'playback'}_keywords",
        [],
    )
    for keyword in keywords:
        for _, name in devices:
            if str(keyword).lower() in name.lower():
                return name
    if devices:
        return devices[-1][1]
    raise RuntimeError(f"No PulseAudio {kind} devices found.")


def audio_report() -> str:
    lines = ["PulseAudio capture sources:"]
    for idx, name in _pactl_lines("source"):
        lines.append(f"  {idx}: {name}")
    lines.append("PulseAudio playback sinks:")
    for idx, name in _pactl_lines("sink"):
        lines.append(f"  {idx}: {name}")
    try:
        lines.append(
            f"Selected source: {choose_pulse_device('source', get('audio.capture_source', 'auto'))}"
        )
    except Exception as e:
        lines.append(f"Selected source: ERROR {e}")
    try:
        lines.append(
            f"Selected sink: {choose_pulse_device('sink', get('audio.playback_sink', 'auto'))}"
        )
    except Exception as e:
        lines.append(f"Selected sink: ERROR {e}")
    return "\n".join(lines)


def play_wav(path: str | Path, sink: str | None = None) -> None:
    sink = choose_pulse_device("sink", sink or get("audio.playback_sink", "auto"))
    env = os.environ.copy()
    env["PULSE_SINK"] = sink
    subprocess.run(["paplay", str(path)], env=env, check=True)


class LiveMicrophone:
    """Turn-based human utterance recorder using PulseAudio + simple endpointing."""

    def __init__(self):
        self.source = choose_pulse_device("source", get("audio.capture_source", "auto"))
        self.rate = int(get("audio.sample_rate", 16000))
        self.channels = int(get("audio.channels", 1))
        self.chunk_ms = int(get("audio.chunk_ms", 100))
        self.chunk_samples = self.rate * self.chunk_ms // 1000
        self.chunk_bytes = self.chunk_samples * self.channels * 2
        self.threshold = float(get("audio.energy_threshold", 0.010))
        self.start_chunks = int(get("audio.speech_start_chunks", 2))
        self.end_silence = float(get("audio.end_silence_seconds", 1.0))
        self.max_seconds = float(get("audio.max_utterance_seconds", 15.0))
        self.preroll_seconds = float(get("audio.preroll_seconds", 0.4))

    @staticmethod
    def _rms(raw: bytes) -> float:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if x.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(x * x) + 1e-12))

    def record_utterance(self, output_path: str | Path, *, debug: bool = False) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "parec",
            "--device",
            self.source,
            "--format=s16le",
            f"--rate={self.rate}",
            f"--channels={self.channels}",
            "--raw",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        preroll_chunks = max(1, round(self.preroll_seconds * 1000 / self.chunk_ms))
        pre = deque(maxlen=preroll_chunks)
        captured: list[bytes] = []
        speaking = False
        hot_chunks = 0
        silence_sec = 0.0
        total_sec = 0.0

        try:
            while total_sec < self.max_seconds:
                raw = proc.stdout.read(self.chunk_bytes) if proc.stdout else b""
                if len(raw) < self.chunk_bytes:
                    break
                total_sec += self.chunk_ms / 1000.0
                rms = self._rms(raw)
                is_hot = rms >= self.threshold
                if debug:
                    print(f"[MIC] {total_sec:4.1f}s rms={rms:.4f} hot={is_hot}")

                if not speaking:
                    pre.append(raw)
                    hot_chunks = hot_chunks + 1 if is_hot else 0
                    if hot_chunks >= self.start_chunks:
                        speaking = True
                        captured.extend(pre)
                        silence_sec = 0.0
                else:
                    captured.append(raw)
                    if is_hot:
                        silence_sec = 0.0
                    else:
                        silence_sec += self.chunk_ms / 1000.0
                        if silence_sec >= self.end_silence:
                            break
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()

        if not speaking or not captured:
            raise RuntimeError(
                f"No utterance detected on source '{self.source}'. "
                "Check the selected microphone or lower audio.energy_threshold."
            )

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)
            wf.setframerate(self.rate)
            wf.writeframes(b"".join(captured))
        return output_path


def record_runtime_utterance(tag: str = "answer", debug: bool = False) -> Path:
    runtime = project_path("project.runtime_dir") / "mic"
    runtime.mkdir(parents=True, exist_ok=True)
    path = runtime / f"{tag}_{int(time.time()*1000)}.wav"
    return LiveMicrophone().record_utterance(path, debug=debug)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--record")
    parser.add_argument("--play")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.report:
        print(audio_report())
    if args.record:
        print(LiveMicrophone().record_utterance(args.record, debug=args.debug))
    if args.play:
        play_wav(args.play)
