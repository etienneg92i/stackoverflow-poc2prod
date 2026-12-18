from streamlit.testing.v1 import AppTest

APP = "../streamlit_app.py"


def run_app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_starts_with_empty_state():
    at = run_app()
    text = " ".join(m.value for m in at.markdown)
    assert "Tag Predictor" in text
    assert "Tapez un titre" in text


def test_single_prediction():
    at = run_app()
    at.text_input(key="title").set_value("How to parse JSON in Python?").run()
    assert not at.exception, at.exception
    assert not at.error
    assert any("tag-big" in m.value and "python" in m.value for m in at.markdown)


def test_batch_prediction():
    at = run_app()
    at.text_area[0].set_value("How to parse JSON in Python?\n\njQuery click event fires twice").run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    df = at.session_state.batch
    assert df["titre"].tolist() == ["How to parse JSON in Python?", "jQuery click event fires twice"]
    assert df["tag"].tolist() == ["python", "jquery"]


def test_falls_back_to_local_models_when_api_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")   # port fermé
    at = run_app()
    assert any("API injoignable" in m.value for m in at.markdown)
    at.text_input(key="title").set_value("Java NullPointerException when calling method").run()
    assert not at.exception, at.exception
    assert any("tag-big" in m.value and "java" in m.value for m in at.markdown)


def test_fallback_is_retried_when_the_api_comes_back(monkeypatch):
    """Après un échec (API en veille), l'app ne reste pas bloquée en mode secours."""
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = run_app()
    assert any("API injoignable" in m.value for m in at.markdown)
    assert at.button(key="retry_api")
    # « Réessayer » vide l'échec mémorisé : l'app retente l'API au lieu d'attendre.
    at.button(key="retry_api").click().run()
    assert not at.exception, at.exception
    assert any("API injoignable" in m.value for m in at.markdown)   # toujours fermée ici


def test_header_and_data_tab_follow_the_training_data():
    """Les chiffres viennent des métriques : ils suivront l'ajout de données."""
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).parent.parent / "models" / "baseline_metrics.json")
                      .read_text())["data"]
    at = run_app()
    hero = " ".join(m.value for m in at.markdown if "hero" in m.value)
    assert f"{data['n_train']:,}".replace(",", "\u202f") in hero
    assert "~3" not in hero
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Sources"] == str(len(data["sources"]))
    sources = at.dataframe[-1].value
    assert sources["questions"].tolist() == list(data["sources"].values())

