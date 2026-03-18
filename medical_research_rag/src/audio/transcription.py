"""Audio transcription helpers for hands-free medical search."""

from __future__ import annotations

from io import BytesIO

from src.config.settings import settings


def transcribe_audio_bytes(file_bytes: bytes, file_name: str = "voice_input.wav") -> str:
    """Transcribe audio bytes to text using OpenAI audio transcription."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai is not installed. Run `pip install -r requirements.txt`.") from exc

    client = OpenAI(api_key=settings.openai_api_key)
    audio_stream = BytesIO(file_bytes)
    audio_stream.name = file_name
    response = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=audio_stream,
    )
    return getattr(response, "text", "").strip()
