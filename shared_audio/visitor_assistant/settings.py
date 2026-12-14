"""Load the three settings consumed by shared speech and text workers.

Dialogue model/policy settings live in app/, not in this audio configuration.
Unknown keys are rejected so a misspelled setting cannot silently do nothing.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_settings(root=ROOT):
    defaults = json.loads(Path(__file__).with_name('defaults.json').read_text())
    path = Path(root) / 'config/visitor_assistant.json'
    data = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(data, dict) or set(data) - set(defaults):
        raise ValueError('Unknown audio/text settings; check config/visitor_assistant.json')
    defaults.update(data)
    for key in ('models_dir', 'asr_model', 'asr_compute_type'):
        if not isinstance(defaults[key], str) or not defaults[key].strip():
            raise ValueError(key + ' must be a nonempty string')
    model_path = Path(defaults['models_dir'])
    if model_path.is_absolute() or '..' in model_path.parts:
        raise ValueError('models_dir must stay inside the project')
    return defaults
