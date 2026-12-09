from streamlit.testing.v1 import AppTest

APP = "../streamlit_app.py"


def run_app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_starts_with_empty_state():
    at = run_app()
    assert at.title[0].value == "StackOverflow Tag Predictor"
    assert any("Saisissez un titre" in i.value for i in at.info)


def test_single_prediction():
    at = run_app()
    at.text_input(key="title").set_value("How to parse JSON in Python?").run()
    assert not at.exception, at.exception
    assert not at.error
    assert any("python" in m.value for m in at.markdown)
    assert at.metric[0].label == "Confiance"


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
    assert any("API injoignable" in w.value for w in at.warning)
    at.text_input(key="title").set_value("Java NullPointerException when calling method").run()
    assert not at.exception, at.exception
    assert any("java" in m.value for m in at.markdown)
