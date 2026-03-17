"""Utilities for loading cleaned PubMed records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json_records(file_path: Path) -> list[dict[str, Any]]:
    """Load cleaned paper records from a JSON file."""
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)
