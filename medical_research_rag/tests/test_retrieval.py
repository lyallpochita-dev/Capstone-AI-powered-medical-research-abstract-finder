from src.evaluation.metrics import precision_at_k
from src.retrieval.hybrid_search import hybrid_search


class DummyEmbedder:
    def embed_query(self, query: str):
        return [[1.0, 0.0]]


class DummyStore:
    def search(self, query_embedding, top_k=10):
        return [
            {"pmid": "1", "title": "A", "abstract": "A", "year": 2024, "mesh_terms": ["Cancer"]},
            {"pmid": "2", "title": "B", "abstract": "B", "year": 2021, "mesh_terms": ["Diabetes"]},
        ]


def test_hybrid_search_applies_filters():
    results = hybrid_search(
        "cancer therapy",
        embedder=DummyEmbedder(),
        store=DummyStore(),
        top_k=10,
        year_filter=2022,
        mesh_filter="cancer",
    )
    assert len(results) == 1
    assert results[0]["pmid"] == "1"


def test_precision_at_k():
    score = precision_at_k(["1", "2", "3"], {"1", "4"}, 2)
    assert score == 0.5
