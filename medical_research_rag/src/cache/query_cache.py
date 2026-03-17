"""Persistent query-result cache used by live PubMed search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class QueryCache:
    """Simple JSON-backed cache keyed by normalized query hash."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        with self.cache_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _save(self) -> None:
        with self.cache_path.open("w", encoding="utf-8") as file:
            json.dump(self._cache, file, indent=2, ensure_ascii=False)

    @staticmethod
    def build_key(query: str, year_filter: int | None, mesh_term: str | None) -> str:
        raw = f"{query.strip().lower()}|{year_filter or ''}|{(mesh_term or '').strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, year_filter: int | None, mesh_term: str | None) -> Any | None:
        key = self.build_key(query, year_filter, mesh_term)
        return self._cache.get(key)

    def set(self, query: str, year_filter: int | None, mesh_term: str | None, value: Any) -> None:
        key = self.build_key(query, year_filter, mesh_term)
        self._cache[key] = value
        self._save()
