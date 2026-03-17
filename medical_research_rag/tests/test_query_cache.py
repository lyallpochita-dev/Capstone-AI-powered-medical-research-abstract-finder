from pathlib import Path

from src.cache.query_cache import QueryCache


def test_query_cache_roundtrip(tmp_path: Path):
    cache = QueryCache(tmp_path / "query_cache.json")
    payload = [{"title": "Paper A", "pmid": "123"}]
    cache.set("cancer treatment", 2022, "cancer", payload)

    result = cache.get("cancer treatment", 2022, "cancer")
    assert result == payload
