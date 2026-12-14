"""Default Piper voice location shared with the enrollment speech worker."""

from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / 'tts_models/en_US-amy-low.onnx'
