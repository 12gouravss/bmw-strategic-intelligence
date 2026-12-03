from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_analysis_has_sections():
    r = client.get("/analysis")
    assert r.status_code == 200
    data = r.json()
    for key in ["recommendations", "risks", "opportunities", "ceo_briefing"]:
        assert key in data


def test_section_recommendations():
    r = client.get("/analysis/recommendations")
    assert r.status_code == 200


def test_unknown_section_returns_404():
    r = client.get("/analysis/nonsense")
    assert r.status_code == 404


def test_ask_with_mock_backend():
    r = client.post("/ask", json={"question": "What is BMW's EV strategy?"})
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] == "mock"
    assert len(body["answer"]) > 0
    assert isinstance(body["sources"], list)
