"""Optional LangSmith tracing helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.config.settings import settings


def traceable_if_available(name: str, run_type: str = "chain") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Return a LangSmith traceable decorator when available, otherwise a no-op."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if not settings.langsmith_tracing:
            return func
        try:
            from langsmith import traceable
        except ImportError:
            return func
        return traceable(name=name, run_type=run_type, project_name=settings.langsmith_project)(func)

    return decorator
