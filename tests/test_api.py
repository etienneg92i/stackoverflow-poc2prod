from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "baseline" in body["models"]


def test_index_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_predict_baseline():
    r = client.post("/predict", json={"title": "How to parse JSON in Python?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "baseline"
    assert len(body["predictions"]) == 3
    assert body["tag"] == body["predictions"][0]["tag"]
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert all(0 <= p <= 1 for p in probs)


def test_predict_obvious_titles():
    for title, tag in [("jQuery click event fires twice", "jquery"),
                       ("How to parse JSON in Python?", "python"),
                       ("Java NullPointerException when calling method", "java"),
                       ("Android activity crashes on rotation", "android")]:
        r = client.post("/predict", json={"title": title})
        assert r.json()["tag"] == tag, (title, r.json())


def test_predict_rejects_empty_title():
    assert client.post("/predict", json={"title": ""}).status_code == 422
    assert client.post("/predict", json={"title": "   "}).status_code == 422


def test_predict_rejects_bad_params():
    assert client.post("/predict", json={"title": "x", "model": "gpt"}).status_code == 422
    assert client.post("/predict", json={"title": "x", "top_k": 0}).status_code == 422
