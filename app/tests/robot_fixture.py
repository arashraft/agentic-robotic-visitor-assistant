"""Use the shipped native helpers, so regression tests cannot drift from runtime."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'native'))
