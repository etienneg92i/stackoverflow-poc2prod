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

API_URL = os.environ.get("API_URL", "").strip().rstrip("/")
WAKE_TIMEOUT = 75          # s : sur le plan gratuit de Render, l'API met ~30-60 s à sortir de veille
RETRY_AFTER = 30           # s : en mode secours, on retente l'API au plus toutes les 30 s
MAX_TITLES = 1000          # par lot dans l'interface
API_CHUNK = 100            # limite de l'API par requête
LOW_CONFIDENCE = 0.40
MODEL_COLORS = {"baseline": "#257de0", "bert": "#f47230"}   # palette validée (CVD-safe)
SHORT_NAMES = {"baseline": "TF-IDF", "bert": "BERT"}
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


def hbar_chart(df, value, value_title, color, fmt, x_max):
    """Barres horizontales triées, valeur écrite au bout de chaque barre (pas d'axe X)."""
    order = df.sort_values(value, ascending=False)["tag"].tolist()
    df = df.assign(track=x_max / 1.12)   # piste grise = valeur maximale possible
    base = alt.Chart(df).encode(
        y=alt.Y("tag:N", sort=order, title=None, scale=alt.Scale(paddingInner=0.4),
                axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelPadding=10,
                              labelOverlap=False, labelLimit=0, labelColor="#3f3f46",
                              minExtent=96)),   # largeur réservée : la police peut charger après
        x=alt.X(f"{value}:Q", axis=None, scale=alt.Scale(domain=[0, x_max])),
        tooltip=[alt.Tooltip("tag:N", title="Tag"),
                 alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)],
    )
    track = alt.Chart(df).mark_bar(color="#f1f1f4", cornerRadius=4).encode(
        y=alt.Y("tag:N", sort=order),
        x=alt.X("track:Q", axis=None, scale=alt.Scale(domain=[0, x_max])))
    bars = base.mark_bar(color=color, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=600,
                            color="#52525b").encode(text=alt.Text(f"{value}:Q", format=fmt))
    return ((track + bars + labels).properties(height=30 * len(df) + 6, background="transparent")
            .configure_view(stroke=None)
            .configure(locale={"number": {"decimal": ",", "thousands": " ",
                                          "grouping": [3], "currency": ["", " €"],
                                          "percent": " %"}}))


def ring(prob: float, color: str) -> str:
    c = 2 * math.pi * 38
    return (f'<div class="ring"><svg width="92" height="92">'
            f'<circle cx="46" cy="46" r="38" fill="none" stroke="#eeeef2" stroke-width="8"/>'
            f'<circle cx="46" cy="46" r="38" fill="none" stroke="{color}" stroke-width="8" '
            f'stroke-linecap="round" stroke-dasharray="{prob * c:.1f} {c:.1f}"/></svg>'
            f'<div class="val"><div><b>{fr_pct(prob)}</b><small>confiance</small></div></div></div>')


def show_result(preds, model_id, info):
    tag, prob = preds[0]
    color = MODEL_COLORS[model_id]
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
        raw(f'<div class="side-model"><span class="dot" style="background:{MODEL_COLORS[m]}">'
            f'</span><b>{SHORT_NAMES[m]}</b><span class="chip">{esc(models[m]["kind"])}</span></div>')
    st.write("")
    if backend.mode == "api":
        st.link_button("Documentation de l'API", f"{backend.url}/docs",
                       icon=":material/api:", width="stretch")
    st.link_button("Code source", REPO_URL, icon=":material/code:", width="stretch")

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
     20 plus fréquents de StackOverflow, avec la probabilité de chaque tag.</p>
  <div class="stats">
    <div class="stat"><b>20</b><small>tags reconnus</small></div>
    <div class="stat"><b>{len(available)}</b><small>modèle{'s' if len(available) > 1 else ''} en ligne</small></div>
    <div class="stat"><b>~3 300</b><small>questions d'entraînement</small></div>
    <div class="stat"><b>{best_acc}</b><small>meilleure accuracy</small></div>
  </div>
</div>""")

tab_single, tab_batch, tab_models = st.tabs([
    ":material/search: Prédire", ":material/table_rows: Plusieurs titres",
    ":material/insights: Modèles"])

choices = (["compare"] if len(available) > 1 else []) + available
label_of = {"compare": "Comparer les deux", **SHORT_NAMES}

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
            mode = st.segmented_control("Modèle", choices, default=choices[0],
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
                "Modèle", available, key="batch_model", format_func=SHORT_NAMES.get,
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
            st.altair_chart(hbar_chart(counts, "titres", "Titres", MODEL_COLORS[used], "d",
                                       counts["titres"].max() * 1.12), width="stretch")

# --- Modèles
with tab_models:
    raw("""<p style="color:#52525b;max-width:760px">Entraînés sur les questions StackOverflow
           de <code>data/raw/</code> : on garde le tag principal de chaque question parmi
           <b>20 tags suivis</b>, split train/test 80/20 stratifié par fichier source.
           Scores mesurés sur le jeu de test.</p>""")
    cols = st.columns(len(models))
    for col, m in zip(cols, models.values()):
        with col, st.container(key=f"card-model-{m['id']}"):
            pct = lambda v: fr_pct(v, 1)  # noqa: E731
            dispo = ('<span class="chip on">En ligne</span>' if m["available"]
                     else '<span class="chip off">Non déployé</span>')
            raw(f"""
                <div class="model-card" style="--c:{MODEL_COLORS.get(m['id'], '#999')}">
                  <h4>{esc(m['name'])}</h4>
                  <div class="sub"><span class="chip">{esc(m['kind'])}</span>{dispo}</div>
                  <div class="kpis">
                    <div class="kpi"><b>{pct(m['accuracy'])}</b><small>Accuracy</small></div>
                    <div class="kpi"><b>{pct(m['f1_macro'])}</b><small>F1 macro</small></div>
                    <div class="kpi"><b>{pct(m['f1_weighted'])}</b><small>F1 pondéré</small></div>
                  </div>
                </div>""")
    st.caption("Accuracy : part des titres bien classés. F1 macro : moyenne du F1 de chaque tag, "
               "chaque tag ayant le même poids, il pénalise un modèle qui néglige les tags rares.")

    with st.container(key="card-tags"):
        try:
            tag_list = fetch_tags(backend, BACKEND_KEY)
            raw(f'<p class="card-title">Les {len(tag_list)} tags reconnus</p>')
            raw('<div class="tags">' + "".join(f"<span>{esc(t)}</span>" for t in tag_list)
                + "</div>")
        except BackendError as e:
            st.caption(f"Liste des tags indisponible : {e}")

raw(f"""<div class="foot">Projet <i>From PoC to Prod</i> · EPF 5A ·
        <a href="{REPO_URL}" target="_blank">GitHub</a></div>""")
