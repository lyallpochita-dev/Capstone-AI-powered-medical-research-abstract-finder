"""Custom Streamlit component wrapper for browser speech recognition."""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components


_COMPONENT_DIR = Path(__file__).resolve().parent / "voice_input_component"
_voice_input_component = components.declare_component(
    "browser_voice_input",
    path=str(_COMPONENT_DIR),
)


def browser_voice_input(label: str = "Start voice input", key: str | None = None):
    """Render a browser speech-recognition component and return transcript payloads."""
    return _voice_input_component(label=label, key=key, default=None)
