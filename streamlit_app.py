"""Interface Streamlit du prédicteur de tags StackOverflow.

    streamlit run streamlit_app.py                                   # modèles chargés dans l'app
    API_URL=http://127.0.0.1:8000 streamlit run streamlit_app.py     # passe par l'API FastAPI

Si API_URL est défini mais que l'API ne répond pas, l'app bascule sur les modèles locaux.
"""
import html
import math
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.data import source_label

API_URL = os.environ.get("API_URL", "").strip().rstrip("/")
WAKE_TIMEOUT = 75          # s : sur le plan gratuit de Render, l'API met ~30-60 s à sortir de veille
RETRY_AFTER = 30           # s : en mode secours, on retente l'API au plus toutes les 30 s
MAX_TITLES = 1000          # par lot dans l'interface
API_CHUNK = 100            # limite de l'API par requête
LOW_CONFIDENCE = 0.40
MODEL_COLORS = {"baseline": "#257de0", "bert": "#f47230"}   # palette validée (CVD-safe)
SHORT_NAMES = {"baseline": "TF-IDF", "bert": "BERT"}
DATA_COLOR = "#666666"     # volumes de données : encre secondaire, pas la couleur d'un modèle
RARE_TAG = 30              # en dessous, un tag a peu d'exemples d'entraînement


def color_of(model_id: str) -> str:
    return MODEL_COLORS.get(model_id, DATA_COLOR)


def short_of(model_id: str) -> str:
    return SHORT_NAMES.get(model_id, model_id)
CSS = Path(__file__).parent / "assets" / "style.css"
REPO_URL = "https://github.com/etienneg92i/stackoverflow-poc2prod"
EXAMPLES = [
    "How to parse JSON in Python?",
    "jQuery click event fires twice",
    "Java NullPointerException when calling method",
    "Android activity crashes on rotation",
    "Center a div horizontally with CSS",
    "SQL query to join two tables on multiple columns",
]


# ---------------------------------------------------------------- backends

class BackendError(Exception):
    pass


class ApiBackend:
    """Appelle l'API FastAPI."""
    mode = "api"

    def __init__(self, url: str):
        self.url = url
        import requests   # importé seulement si une API est configurée
        self.requests = requests
        self.session = requests.Session()

    def _call(self, method: str, path: str, timeout: float = 60, **kw):
        try:
            r = self.session.request(method, self.url + path, timeout=timeout, **kw)
        except self.requests.RequestException as e:
            raise BackendError(f"L'API ne répond pas ({e.__class__.__name__}).") from e
        if not r.ok:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str):
                detail = f"erreur HTTP {r.status_code}"
            raise BackendError(detail)
        try:
            return r.json()
        except ValueError as e:   # ex. page HTML d'un Space en cours de réveil
            raise BackendError("réponse inattendue (le service démarre peut-être).") from e

    def health(self):
        return self._call("GET", "/health", timeout=WAKE_TIMEOUT)

    def models(self):
        return self._call("GET", "/models")

    def tags(self):
        return self._call("GET", "/tags")

    def predict(self, titles, model, top_k):
        out = []
        for i in range(0, len(titles), API_CHUNK):
            body = {"titles": titles[i:i + API_CHUNK], "model": model, "top_k": top_k}
            res = self._call("POST", "/predict/batch", json=body)["results"]
            out += [[(p["tag"], p["probability"]) for p in r["predictions"]] for r in res]
        return out


class LocalBackend:
    """Charge les modèles dans le process Streamlit (pratique pour un déploiement en un seul service)."""
    mode = "local"
    url = None

    def health(self):
        from src.registry import available_models
        return {"status": "ok", "models": available_models()}

    def models(self):
        from src.registry import models_info
        return models_info()

    def tags(self):
        from src.predict import all_tags
        return all_tags()

    def predict(self, titles, model, top_k):
        from src.predict import predict_tags_batch
        return predict_tags_batch(titles, model, top_k)


@st.cache_resource(ttl=600, show_spinner="Connexion à l'API (si elle dormait : jusqu'à 1 min)…")
def _connect(api_url: str) -> ApiBackend:
    """API joignable, ou BackendError. Un échec n'est pas mis en cache : on retentera."""
    api = ApiBackend(api_url)
    api.health()
    return api


@st.cache_resource
def _failures() -> dict:
    """Dernier échec de connexion par URL : (instant, message), partagé entre les sessions."""
    return {}


def get_backend(api_url: str):
    """Renvoie (backend, message d'avertissement éventuel).

    Si l'API ne répond pas (le plus souvent : elle sort de veille), on utilise les modèles
    locaux, mais on la retente dès RETRY_AFTER secondes plus tard au lieu de rester en
    mode secours.
    """
    if not api_url:
        return LocalBackend(), None
    failed = _failures().get(api_url)
    if failed and time.monotonic() - failed[0] < RETRY_AFTER:
        return LocalBackend(), failed[1]
    try:
        api = _connect(api_url)
    except BackendError as e:
        msg = f"API injoignable ({api_url}) : {e} Modèles locaux utilisés."
        _failures()[api_url] = (time.monotonic(), msg)
        return LocalBackend(), msg
    _failures().pop(api_url, None)
    return api, None


# Les caches sont séparés par mode (`key`) : un résultat du mode secours ne doit pas
# survivre au retour de l'API (BERT afficherait « Non déployé »).
@st.cache_data(ttl=300, show_spinner=False)
def fetch_models(_backend, key: str):
    return _backend.models()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tags(_backend, key: str):
    return _backend.tags()


@st.cache_data(max_entries=1000, show_spinner=False)
def predict(titles: tuple[str, ...], model: str, top_k: int, key: str = ""):
    return BACKEND.predict(list(titles), model, top_k)


# ---------------------------------------------------------------- composants visuels

TAG_ICON = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L2 12V2h10l8.6 8.6a2 2 0 0 1 0 2.8z"/>'
            '<circle cx="7" cy="7" r="1.4" fill="#fff"/></svg>')


def raw(markup: str):
    """Affiche du HTML. Tout sur une ligne : le markdown ne doit pas y voir de bloc de code."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def fr_pct(value, decimals=0) -> str:
    """0.596 -> '59,6 %' (format français)."""
    if value is None:
        return "–"
    return f"{value * 100:.{decimals}f}".replace(".", ",") + " %"


def hbar_chart(df, value, value_title, color, fmt, x_max, cat="tag", cat_title="Tag",
               sort=True):
    """Barres horizontales (triées si `sort`), valeur écrite au bout de chaque barre."""
    order = (df.sort_values(value, ascending=False) if sort else df)[cat].tolist()
    df = df.assign(track=x_max / 1.12)   # piste grise = valeur maximale possible
    base = alt.Chart(df).encode(
        y=alt.Y(f"{cat}:N", sort=order, title=None, scale=alt.Scale(paddingInner=0.4),
                axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelPadding=10,
                              labelOverlap=False, labelLimit=0, labelColor="#3f3f46",
                              minExtent=96)),   # largeur réservée : la police peut charger après
        x=alt.X(f"{value}:Q", axis=None, scale=alt.Scale(domain=[0, x_max])),
        tooltip=[alt.Tooltip(f"{cat}:N", title=cat_title),
                 alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)],
    )
    track = alt.Chart(df).mark_bar(color="#f1f1f4", cornerRadius=4).encode(
        y=alt.Y(f"{cat}:N", sort=order),
        x=alt.X("track:Q", axis=None, scale=alt.Scale(domain=[0, x_max])))
    bars = base.mark_bar(color=color, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=600,
                            color="#52525b").encode(text=alt.Text(f"{value}:Q", format=fmt))
    return _finish((track + bars + labels).properties(height=30 * len(df) + 6))


LOCALE = {"number": {"decimal": ",", "thousands": " ", "grouping": [3],
                     "currency": ["", " €"], "percent": " %"}}


def _finish(chart):
    return (chart.properties(background="transparent").configure_view(stroke=None)
            .configure(locale=LOCALE))


N_TEST_TITLE = "Titres de test"
MODEL_TITLE = "Modèle"
MODEL_FIELD = "model_name:N"
ACC_FIELD = "accuracy:Q"


def grouped_bars(df, cat_order):
    """Accuracy par source et par modèle : barres groupées, valeur au bout, légende en haut."""
    present = set(df["model"])
    models_order = [m for m in MODEL_COLORS if m in present] + sorted(present - set(MODEL_COLORS))
    names = [short_of(m) for m in models_order]
    color = alt.Color(MODEL_FIELD, title=None,
                      scale=alt.Scale(domain=names, range=[color_of(m) for m in models_order]),
                      legend=alt.Legend(orient="top", labelFontSize=12, symbolType="square"))
    base = alt.Chart(df).encode(
        y=alt.Y("source_label:N", sort=cat_order, title=None,
                axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelPadding=10,
                              labelLimit=0, labelColor="#3f3f46", minExtent=140)),
        # paddingInner : un filet de fond entre les barres de deux modèles voisines
        yOffset=alt.YOffset(MODEL_FIELD, sort=names, scale=alt.Scale(paddingInner=0.12)),
        x=alt.X(ACC_FIELD, axis=None, scale=alt.Scale(domain=[0, 1.12])),
        tooltip=[alt.Tooltip("source_label:N", title="Source"),
                 alt.Tooltip(MODEL_FIELD, title=MODEL_TITLE),
                 alt.Tooltip(ACC_FIELD, title="Accuracy", format=".1%"),
                 alt.Tooltip("f1_macro:Q", title="F1 macro", format=".1%"),
                 alt.Tooltip("n:Q", title=N_TEST_TITLE)])
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=color)
    labels = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=600,
                            color="#52525b").encode(text=alt.Text(ACC_FIELD, format=".0%"))
    height = df["source_label"].nunique() * (20 * len(models_order) + 16)
    return _finish((bars + labels).properties(height=height))


def ring(prob: float, color: str) -> str:
    c = 2 * math.pi * 38
    return (f'<div class="ring"><svg width="92" height="92">'
            f'<circle cx="46" cy="46" r="38" fill="none" stroke="#eeeef2" stroke-width="8"/>'
            f'<circle cx="46" cy="46" r="38" fill="none" stroke="{color}" stroke-width="8" '
            f'stroke-linecap="round" stroke-dasharray="{prob * c:.1f} {c:.1f}"/></svg>'
            f'<div class="val"><div><b>{fr_pct(prob)}</b><small>confiance</small></div></div></div>')


def show_result(preds, model_id, info):
    tag, prob = preds[0]
    color = color_of(model_id)
    with st.container(key=f"card-res-{model_id}"):
        raw(f"""
            <div class="res-head">
              <span class="dot" style="background:{color}"></span>
              <span class="name">{esc(info['name'])}</span>
              <span class="chip">{esc(info['kind'])}</span>
            </div>
            <div class="res-main">
              <div><div class="lbl">Tag prédit</div>
                <span class="tag-big" style="background:{color}17;box-shadow:inset 0 0 0 1px {color}40">
                  {esc(tag)}</span></div>
              {ring(prob, color)}
            </div>""")
        if prob < LOW_CONFIDENCE:
            raw('<div class="low">Confiance faible : le titre est peut-être ambigu '
                'ou ne relève d\'aucun des 20 tags connus.</div>')
        df = pd.DataFrame(preds, columns=["tag", "probability"])
        st.altair_chart(hbar_chart(df, "probability", "Probabilité", color, ".0%", 1.12),
                        width="stretch")


def run_or_error(fn, *args):
    try:
        return fn(*args)
    except BackendError as e:
        st.error(f"Échec de la prédiction : {e}", icon=":material/error:")
    except Exception as e:  # noqa: BLE001 - on affiche plutôt que planter la page
        st.error(f"Erreur inattendue : {e}", icon=":material/error:")
    return None


# ---------------------------------------------------------------- page

st.set_page_config(page_title="StackOverflow Tag Predictor", page_icon=":material/sell:",
                   layout="wide")
st.html(f"<style>{CSS.read_text(encoding='utf-8')}</style>")

backend, warning = get_backend(API_URL)
BACKEND, BACKEND_KEY = backend, f"{backend.mode}:{API_URL}"
try:
    models = {m["id"]: m for m in fetch_models(backend, BACKEND_KEY)}
except BackendError as e:
    st.error(f"Impossible de récupérer la liste des modèles : {e}")
    st.stop()
available = [m for m, info in models.items() if info["available"]]
if not available:
    st.error("Aucun modèle n'est disponible sur ce serveur.")
    st.stop()

# --- Barre latérale : identité, état du service, liens
with st.sidebar:
    raw(f"""<div class="brand"><div class="logo">{TAG_ICON}</div>
            <div><b>Tag Predictor</b><small>From PoC to Prod · EPF 5A</small></div></div>""")
    if warning:
        state = ("#d97706", "#fde9c8", "Mode local (secours)", esc(warning))
    elif backend.mode == "api":
        state = ("#16a34a", "#d7f2e0", "API connectée", f"<code>{esc(backend.url)}</code>")
    else:
        state = ("#257de0", "#d9e8fa", "Mode local", "Modèles chargés dans l'application.")
    raw(f"""<div class="status" style="--c:{state[0]};--halo:{state[1]}">
            <span class="pulse"></span><div><b>{state[2]}</b>{state[3]}</div></div>""")
    if warning and st.button("Réessayer l'API", key="retry_api", icon=":material/refresh:",
                             width="stretch"):
        _failures().clear()
        st.rerun()
    st.write("")
    st.markdown("**Modèles servis**")
    for m in available:
        raw(f'<div class="side-model"><span class="dot" style="background:{color_of(m)}">'
            f'</span><b>{esc(short_of(m))}</b><span class="chip">{esc(models[m]["kind"])}</span></div>')
    st.write("")
    if backend.mode == "api":
        st.link_button("Documentation de l'API", f"{backend.url}/docs",
                       icon=":material/api:", width="stretch")
    st.link_button("Code source", REPO_URL, icon=":material/code:", width="stretch")

# --- Données (d'après les métriques du baseline, réentraîné à chaque ajout de données)
DATA = (models.get("baseline") or {}).get("data") or {}
SOURCES = DATA.get("sources") or {}          # questions retenues par fichier, ordre d'ajout
try:
    TAGS = fetch_tags(backend, BACKEND_KEY)
except BackendError:
    TAGS = sorted(DATA.get("by_tag") or {})
n_train = DATA.get("n_train")


def fr_int(n) -> str:
    return f"{n:,}".replace(",", " ") if isinstance(n, int) else "–"


# --- En-tête
best = max((m for m in models.values() if m["accuracy"]), key=lambda m: m["accuracy"],
           default=None)
best_acc = fr_pct(best["accuracy"]) if best else "–"
raw(f"""
<div class="hero">
  <span class="eyebrow">{TAG_ICON.replace('width="20" height="20"', 'width="13" height="13"')}
    Classification de questions</span>
  <div class="title">StackOverflow <span>Tag Predictor</span></div>
  <p>Collez le titre d'une question : le modèle devine son tag principal parmi les
     {len(TAGS) or 20} tags StackOverflow suivis, avec la probabilité de chaque tag.</p>
  <div class="stats">
    <div class="stat"><b>{len(TAGS) or "–"}</b><small>tags reconnus</small></div>
    <div class="stat"><b>{len(available)}</b><small>modèle{'s' if len(available) > 1 else ''} en ligne</small></div>
    <div class="stat"><b>{fr_int(n_train)}</b><small>questions d'entraînement</small></div>
    <div class="stat"><b>{len(SOURCES) or "–"}</b><small>source{'s' if len(SOURCES) > 1 else ''} de données</small></div>
    <div class="stat"><b>{best_acc}</b><small>meilleure accuracy</small></div>
  </div>
</div>""")

tab_single, tab_batch, tab_models, tab_data = st.tabs([
    ":material/search: Prédire", ":material/table_rows: Plusieurs titres",
    ":material/insights: Modèles", ":material/database: Données"])

choices = (["compare"] if len(available) > 1 else []) + available
label_of = {"compare": "Comparer les modèles", **{m: short_of(m) for m in available}}

# --- Un titre
with tab_single:
    def _use_example():
        if st.session_state.example:
            st.session_state.title = st.session_state.example

    with st.container(key="card-input"):
        raw('<p class="card-title">Votre question</p>')
        st.text_input("Titre de la question", key="title", max_chars=300,
                      placeholder="Ex. : How to parse JSON in Python?",
                      label_visibility="collapsed")
        st.pills("Ou essayez un exemple", EXAMPLES, key="example", on_change=_use_example)
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        with c1:
            mode = st.segmented_control(MODEL_TITLE, choices, default=choices[0],
                                        format_func=label_of.get, key="mode")
        with c2:
            top_k = st.slider("Tags affichés", 1, 10, 5)
    mode = mode or choices[0]

    title = st.session_state.title.strip()
    if title:
        to_run = available if mode == "compare" else [mode]
        results = {}
        with st.spinner("Prédiction…"):
            for m in to_run:
                r = run_or_error(predict, (title,), m, top_k, BACKEND_KEY)
                if r:
                    results[m] = r[0]

        if len(results) == 2:
            tags = {r[0][0] for r in results.values()}
            if len(tags) == 1:
                raw(f'<div class="verdict ok"><span class="ico">✓</span>'
                    f'<span>Les deux modèles s\'accordent sur <b>{esc(tags.pop())}</b>.</span></div>')
            else:
                raw('<div class="verdict ko"><span class="ico">≠</span>'
                    '<span>Les modèles ne sont <b>pas d\'accord</b> sur ce titre.</span></div>')
        cols = st.columns(len(results) or 1)
        for col, (m, preds) in zip(cols, results.items()):
            with col:
                show_result(preds, m, models[m])
    else:
        raw("""<div class="empty"><div class="big">⌨</div>
               <b>Tapez un titre</b> puis Entrée, ou cliquez sur un exemple.<br>
               Le tag prédit et les probabilités s'afficheront ici.</div>""")

# --- Lot de titres
with tab_batch:
    with st.container(key="card-batch-input"):
        raw('<p class="card-title">Classer plusieurs titres</p>')
        st.caption("Jusqu'à 1 000 titres, collés ou importés depuis un CSV. "
                   "Le résultat se télécharge en CSV.")
        source = st.segmented_control("Source", ["Coller des titres", "Importer un CSV"],
                                      default="Coller des titres",
                                      label_visibility="collapsed")
        titles = []
        if source == "Importer un CSV":
            up = st.file_uploader("Fichier CSV", type="csv")
            if up is not None:
                try:
                    df_in = pd.read_csv(up)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Lecture du CSV impossible : {e}")
                    df_in = None
                if df_in is not None and len(df_in.columns):
                    cols = list(df_in.columns)
                    col = st.selectbox("Colonne contenant les titres", cols,
                                       index=cols.index("title") if "title" in cols else 0)
                    titles = df_in[col].dropna().astype(str).tolist()
        else:
            text = st.text_area("Un titre par ligne", height=170,
                                placeholder="\n".join(EXAMPLES[:3]))
            titles = text.splitlines()

        titles = [t.strip()[:300] for t in titles if t.strip()]
        if len(titles) > MAX_TITLES:
            st.warning(f"{len(titles)} titres : seuls les {MAX_TITLES} premiers seront classés.")
            titles = titles[:MAX_TITLES]

        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        with c1:
            batch_model = st.segmented_control(
                MODEL_TITLE, available, key="batch_model", format_func=short_of,
                default="bert" if "bert" in available else available[0]) or available[0]
        with c2:
            go = st.button(f"Classer {len(titles)} titre{'s' if len(titles) > 1 else ''}",
                           type="primary", disabled=not titles, icon=":material/bolt:",
                           width="stretch")
    if go:
        with st.spinner("Classement en cours…"):
            preds = run_or_error(predict, tuple(titles), batch_model, 3, BACKEND_KEY)
        if preds:
            st.session_state.batch = pd.DataFrame({
                "titre": titles,
                "tag": [p[0][0] for p in preds],
                "confiance": [p[0][1] for p in preds],
                "alternatives": [", ".join(f"{t} ({fr_pct(q)})" for t, q in p[1:]) for p in preds],
            })
            st.session_state.batch_model_used = batch_model

    if "batch" in st.session_state:
        df = st.session_state.batch
        used = st.session_state.batch_model_used
        with st.container(key="card-batch-results"):
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.markdown(f'<p class="card-title">Résultats · {esc(models[used]["name"])}</p>',
                        unsafe_allow_html=True)
            c2.download_button("Télécharger CSV", df.to_csv(index=False).encode("utf-8"),
                               file_name="predictions_tags.csv", mime="text/csv",
                               icon=":material/download:", width="stretch")
            k1, k2, k3 = st.columns(3)
            k1.metric("Titres classés", len(df))
            k2.metric("Tags distincts", df["tag"].nunique())
            k3.metric("Confiance moyenne", fr_pct(df["confiance"].mean()))
            st.dataframe(df, hide_index=True, width="stretch", column_config={
                "titre": st.column_config.TextColumn("Titre", width="large"),
                "tag": st.column_config.TextColumn("Tag prédit"),
                "confiance": st.column_config.ProgressColumn(
                    "Confiance", format="percent", min_value=0, max_value=1),
                "alternatives": st.column_config.TextColumn("Autres tags probables",
                                                            width="medium"),
            })
            counts = df["tag"].value_counts().rename_axis("tag").reset_index(name="titres")
            raw('<p class="card-title" style="margin-top:.8rem">Répartition des tags prédits</p>')
            st.altair_chart(hbar_chart(counts, "titres", "Titres", color_of(used), "d",
                                       counts["titres"].max() * 1.12), width="stretch")

# --- Modèles
def trained_on(m: dict) -> str:
    """Sources vues à l'entraînement (BERT n'est pas réentraîné à chaque ajout de données)."""
    data = m.get("data") or {}
    sources = data.get("train_sources") or list(data.get("sources") or {})
    return ", ".join(source_label(x) for x in sources)


def per_source_frame() -> pd.DataFrame:
    rows = [{"model": mid, "model_name": short_of(mid), "source": src,
             "source_label": source_label(src), "accuracy": sc["accuracy"],
             "f1_macro": sc.get("f1_macro"), "n": sc.get("n")}
            for mid, m in models.items() for src, sc in (m.get("by_source") or {}).items()]
    return pd.DataFrame(rows)


with tab_models:
    raw("""<p class="lead">Chaque modèle est évalué sur le même jeu de test : 20 % de chaque
           source de données, mis de côté avant l'entraînement. Un nouveau modèle n'est mis en
           ligne que s'il ne fait pas moins bien que le précédent.</p>""")
    cols = st.columns(len(models))
    for col, m in zip(cols, models.values()):
        with col, st.container(key=f"card-model-{m['id']}"):
            pct = lambda v: fr_pct(v, 1)  # noqa: E731
            if m["available"]:
                dispo = '<span class="chip on">En ligne</span>'
            elif backend.mode == "local" and API_URL:
                dispo = '<span class="chip off">Indisponible en mode secours</span>'
            else:
                dispo = '<span class="chip off">Non déployé</span>'
            seen = trained_on(m)
            raw(f"""
                <div class="model-card" style="--c:{color_of(m['id'])}">
                  <h4>{esc(m['name'])}</h4>
                  <div class="sub"><span class="chip">{esc(m['kind'])}</span>{dispo}</div>
                  <div class="kpis">
                    <div class="kpi"><b>{pct(m['accuracy'])}</b><small>Accuracy</small></div>
                    <div class="kpi"><b>{pct(m['f1_macro'])}</b><small>F1 macro</small></div>
                    <div class="kpi"><b>{pct(m['f1_weighted'])}</b><small>F1 pondéré</small></div>
                  </div>
                  {f'<div class="seen">Entraîné sur : {esc(seen)}</div>' if seen else ''}
                </div>""")
    st.caption("Accuracy : part des titres bien classés. F1 macro : moyenne du F1 de chaque tag, "
               "chaque tag ayant le même poids, il pénalise un modèle qui néglige les tags rares.")

    by_source = per_source_frame()
    if not by_source.empty:
        with st.container(key="card-by-source"):
            raw('<p class="card-title">Accuracy par source de données</p>')
            st.caption("Chaque source a son propre jeu de test : on voit si un modèle généralise "
                       "aux questions récentes, ou s'il oublie les anciennes après un ajout.")
            order = [source_label(x) for x in dict.fromkeys(by_source["source"])]
            st.altair_chart(grouped_bars(by_source, order), width="stretch")
            with st.expander("Voir le tableau"):
                table = (by_source.pivot(index="source_label", columns="model_name",
                                         values="accuracy")
                         .reindex(index=order, columns=list(dict.fromkeys(by_source["model_name"]))))
                table.insert(0, N_TEST_TITLE, by_source.groupby("source_label")["n"].max())
                st.dataframe(table.rename_axis("Source"), width="stretch", column_config={
                    c: st.column_config.NumberColumn(c, format="percent")
                    for c in table.columns if c != N_TEST_TITLE})

# --- Données
with tab_data:
    raw("""<p class="lead">Les données grandissent toutes seules : chaque lundi, le workflow
           d'ingestion récupère les nouvelles questions StackOverflow et propose une PR. Après
           sa fusion, le modèle est réentraîné et cet onglet se met à jour.</p>""")
    if not SOURCES:
        st.info("Les métriques du modèle ne décrivent pas encore ses données d'entraînement.")
    else:
        n_test = DATA.get("n_test")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Questions", fr_int(sum(SOURCES.values())))
        k2.metric("Entraînement", fr_int(n_train))
        k3.metric("Test", fr_int(n_test))
        k4.metric("Sources", len(SOURCES))

        src_df = pd.DataFrame({"source": list(SOURCES), "questions": list(SOURCES.values())})
        src_df["source_label"] = src_df["source"].map(source_label)
        src_df["part"] = src_df["questions"] / src_df["questions"].sum()
        with st.container(key="card-sources"):
            raw('<p class="card-title">Questions par source (dans l\'ordre d\'ajout)</p>')
            st.altair_chart(hbar_chart(src_df, "questions", "Questions", DATA_COLOR, ",d",
                                       src_df["questions"].max() * 1.15, cat="source_label",
                                       cat_title="Source", sort=False), width="stretch")
            st.dataframe(src_df[["source_label", "source", "questions", "part"]], hide_index=True,
                         width="stretch", column_config={
                             "source_label": "Source",
                             "source": st.column_config.TextColumn("Fichier (data/raw/)"),
                             "questions": st.column_config.NumberColumn("Questions", format="localized"),
                             "part": st.column_config.NumberColumn("Part", format="percent")})

        by_tag = DATA.get("by_tag") or {}
        if by_tag:
            tag_df = pd.DataFrame({"tag": list(by_tag), "questions": list(by_tag.values())})
            with st.container(key="card-tag-counts"):
                raw('<p class="card-title">Questions d\'entraînement par tag</p>')
                st.altair_chart(hbar_chart(tag_df, "questions", "Questions", DATA_COLOR, ",d",
                                           tag_df["questions"].max() * 1.15), width="stretch")
                rare = tag_df[tag_df["questions"] < RARE_TAG]["tag"].tolist()
                if rare:
                    st.caption(f"Moins de {RARE_TAG} exemples : {', '.join(rare)}. Ces tags sont "
                               "les plus difficiles à apprendre ; l'ingestion en ajoute chaque semaine.")

    with st.container(key="card-tags"):
        raw(f'<p class="card-title">Les {len(TAGS)} tags suivis</p>')
        raw('<div class="tags">' + "".join(f"<span>{esc(t)}</span>" for t in TAGS) + "</div>")
        st.caption("Liste figée dans data/tags.json : c'est le contrat de l'API et de la tête de "
                   "BERT. Les questions dont le tag principal n'en fait pas partie sont ignorées.")

raw(f"""<div class="foot">Projet <i>From PoC to Prod</i> · EPF 5A ·
        <a href="{REPO_URL}" target="_blank">GitHub</a></div>""")
