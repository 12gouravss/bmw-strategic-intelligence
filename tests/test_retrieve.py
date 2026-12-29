from src import retrieve as r


def test_search_uses_the_measured_choice(monkeypatch):
    """Meaning alone is the default. The full chain stays available."""
    a, b, c = ({"id": i, "text": i} for i in "abc")
    monkeypatch.setattr(r, "vector_search", lambda q, n: [a, b, c][:n])
    monkeypatch.setattr(r, "keyword_index", lambda: type("K", (), {"search": lambda self, q, n: [c]})())
    monkeypatch.setattr(r, "rerank", lambda q, chunks, top_n: chunks[:top_n])
    assert r.retrieve("q", rerank_top=2) == [a, b]
    assert r.retrieve("q", rerank_top=1, how="both") == [c]
