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


def test_models_lists_metrics():
    r = client.get("/models")
    assert r.status_code == 200
    by_id = {m["id"]: m for m in r.json()}
    assert by_id["baseline"]["available"] is True
    assert 0 < by_id["baseline"]["accuracy"] <= 1
    assert "bert" in by_id


def test_tags():
    r = client.get("/tags")
    assert r.status_code == 200
    tags = r.json()
    assert len(tags) == 20
    assert {"python", "java", "javascript"} <= set(tags)


def test_predict_batch():
    titles = ["How to parse JSON in Python?", "jQuery click event fires twice"]
    r = client.post("/predict/batch", json={"titles": titles, "top_k": 2})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["title"] for x in results] == titles
    assert [x["tag"] for x in results] == ["python", "jquery"]
    assert all(len(x["predictions"]) == 2 for x in results)


def test_predict_batch_matches_single():
    title = "Android activity crashes on rotation"
    single = client.post("/predict", json={"title": title, "top_k": 5}).json()
    batch = client.post("/predict/batch", json={"titles": [title], "top_k": 5}).json()
    assert batch["results"][0] == single


def test_predict_batch_rejects_bad_input():
    assert client.post("/predict/batch", json={"titles": []}).status_code == 422
    assert client.post("/predict/batch", json={"titles": ["ok", "  "]}).status_code == 422
    assert client.post("/predict/batch", json={"titles": ["x"] * 101}).status_code == 422


def test_unavailable_model_returns_503(monkeypatch):
    monkeypatch.setattr("src.api.available_models", lambda: ["baseline"])
    r = client.post("/predict", json={"title": "x", "model": "bert"})
    assert r.status_code == 503
