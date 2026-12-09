"""Interface Streamlit du prédicteur de tags StackOverflow.

    streamlit run streamlit_app.py                                   # modèles chargés dans l'app
    API_URL=http://127.0.0.1:8000 streamlit run streamlit_app.py     # passe par l'API FastAPI

Si API_URL est défini mais que l'API ne répond pas, l'app bascule sur les modèles locaux.
"""
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "").strip().rstrip("/")
MAX_TITLES = 1000          # par lot dans l'interface
API_CHUNK = 100            # limite de l'API par requête
LOW_CONFIDENCE = 0.40
MODEL_COLORS = {"baseline": "#257de0", "bert": "#f47230"}   # palette validée (CVD-safe)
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
        self.session = requests.Session()

    def _call(self, method: str, path: str, **kw):
        try:
            r = self.session.request(method, self.url + path, timeout=60, **kw)
        except requests.RequestException as e:
            raise BackendError(f"L'API ne répond pas ({e.__class__.__name__}).") from e
        if not r.ok:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str):
                detail = f"erreur HTTP {r.status_code}"
            raise BackendError(detail)
        return r.json()

    def health(self):
        return self._call("GET", "/health")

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


@st.cache_resource(show_spinner="Connexion au service de prédiction…")
def get_backend(api_url: str):
    """Renvoie (backend, message d'avertissement éventuel)."""
    if api_url:
        api = ApiBackend(api_url)
        try:
            api.health()
            return api, None
        except BackendError as e:
            return LocalBackend(), f"API injoignable ({api_url}) : {e} Modèles locaux utilisés."
    return LocalBackend(), None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_models(api_url: str):
    return get_backend(api_url)[0].models()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tags(api_url: str):
    return get_backend(api_url)[0].tags()


@st.cache_data(max_entries=1000, show_spinner=False)
def predict(titles: tuple[str, ...], model: str, top_k: int, api_url: str = API_URL):
    return get_backend(api_url)[0].predict(list(titles), model, top_k)


# ---------------------------------------------------------------- rendu

def hbar_chart(df, value, value_title, color, fmt, x_max):
    """Barres horizontales triées, valeur écrite au bout de chaque barre (pas d'axe X)."""
    base = alt.Chart(df).encode(
        y=alt.Y("tag:N", sort="-x", title=None, scale=alt.Scale(paddingInner=0.38),
                axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelPadding=8,
                              labelOverlap=False)),
        x=alt.X(f"{value}:Q", axis=None, scale=alt.Scale(domain=[0, x_max])),
        tooltip=[alt.Tooltip("tag:N", title="Tag"),
                 alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)],
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, fontSize=12, color="#555").encode(
        text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=32 * len(df) + 8).configure_view(stroke=None)


def proba_chart(preds, color):
    df = pd.DataFrame(preds, columns=["tag", "probability"])
    return hbar_chart(df, "probability", "Probabilité", color, ".0%", 1.12)


def tag_badge(tag: str, color: str) -> str:
    return (f'<span style="display:inline-block;padding:.15rem .75rem;border-radius:8px;'
            f'font-weight:600;font-size:1.6rem;background:{color}1a;color:#1d1d1f;'
            f'border-left:5px solid {color}">{tag}</span>')


def show_result(preds, model_id, model_name):
    tag, prob = preds[0]
    color = MODEL_COLORS[model_id]
    with st.container(border=True):
        st.caption(model_name)
        left, right = st.columns([3, 2], vertical_alignment="center")
        left.markdown(tag_badge(tag, color), unsafe_allow_html=True)
        right.metric("Confiance", f"{prob:.0%}")
        if prob < LOW_CONFIDENCE:
            st.caption(":material/info: Confiance faible : le titre est peut-être ambigu "
                       "ou ne relève d'aucun des 20 tags connus.")
        st.altair_chart(proba_chart(preds, color), width="stretch")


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
                   layout="centered")

backend, warning = get_backend(API_URL)
try:
    models = {m["id"]: m for m in fetch_models(API_URL)}
except BackendError as e:
    st.error(f"Impossible de récupérer la liste des modèles : {e}")
    st.stop()
available = [m for m, info in models.items() if info["available"]]
if not available:
    st.error("Aucun modèle n'est disponible sur ce serveur.")
    st.stop()

with st.sidebar:
    st.header("Réglages")
    compare = False
    if len(available) > 1:
        compare = st.toggle("Comparer les modèles", value=True,
                            help="Affiche côte à côte la prédiction de chaque modèle.")
    model = st.radio("Modèle", available, format_func=lambda m: models[m]["name"],
                     disabled=compare)
    top_k = st.slider("Nombre de tags affichés", 1, 10, 5)

    st.divider()
    if warning:
        st.warning(warning, icon=":material/warning:")
    elif backend.mode == "api":
        st.success(f"Connecté à l'API  \n`{backend.url}`", icon=":material/cloud_done:")
        st.markdown(f"[Documentation de l'API]({backend.url}/docs)")
    else:
        st.info("Modèles chargés localement dans l'application.", icon=":material/memory:")
    st.caption("Projet *From PoC to Prod* · EPF 5A")

st.title("StackOverflow Tag Predictor")
st.markdown("Tapez le titre d'une question : le modèle prédit son **tag principal** "
            "parmi les 20 plus fréquents de StackOverflow.")

tab_single, tab_batch, tab_models = st.tabs([
    ":material/search: Prédire", ":material/table_rows: Plusieurs titres",
    ":material/analytics: Modèles"])

# --- Un titre
with tab_single:
    def _use_example():
        if st.session_state.example:
            st.session_state.title = st.session_state.example

    st.text_input("Titre de la question", key="title", max_chars=300,
                  placeholder="How to parse JSON in Python?",
                  help="Appuyez sur Entrée pour lancer la prédiction.")
    st.pills("Exemples", EXAMPLES, key="example", on_change=_use_example)

    title = st.session_state.title.strip()
    if title:
        to_run = available if compare else [model]
        results = {}
        with st.spinner("Prédiction…"):
            for m in to_run:
                results[m] = run_or_error(predict, (title,), m, top_k)
        results = {m: r[0] for m, r in results.items() if r}

        if len(results) == 2:
            tags = {r[0][0] for r in results.values()}
            if len(tags) == 1:
                st.success(f"Les deux modèles s'accordent sur **{tags.pop()}**.",
                           icon=":material/check_circle:")
            else:
                st.warning("Les modèles ne sont pas d'accord sur ce titre.",
                           icon=":material/compare_arrows:")
            cols = st.columns(2)
            for col, (m, preds) in zip(cols, results.items()):
                with col:
                    show_result(preds, m, models[m]["name"])
        else:
            for m, preds in results.items():
                show_result(preds, m, models[m]["name"])
    else:
        st.info("Saisissez un titre ou cliquez sur un exemple.", icon=":material/keyboard:")

# --- Lot de titres
with tab_batch:
    st.markdown("Classez d'un coup jusqu'à 1 000 titres, puis téléchargez le résultat en CSV.")
    source = st.segmented_control("Source", ["Coller des titres", "Importer un CSV"],
                                  default="Coller des titres", label_visibility="collapsed")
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
        text = st.text_area("Un titre par ligne", height=180,
                            placeholder="\n".join(EXAMPLES[:3]))
        titles = text.splitlines()

    titles = [t.strip()[:300] for t in titles if t.strip()]
    if len(titles) > MAX_TITLES:
        st.warning(f"{len(titles)} titres : seuls les {MAX_TITLES} premiers seront classés.")
        titles = titles[:MAX_TITLES]

    batch_model = st.radio("Modèle", available, key="batch_model", horizontal=True,
                           format_func=lambda m: models[m]["name"],
                           index=available.index(model))
    if st.button(f"Classer {len(titles)} titre{'s' if len(titles) > 1 else ''}",
                 type="primary", disabled=not titles, icon=":material/play_arrow:"):
        with st.spinner("Classement en cours…"):
            preds = run_or_error(predict, tuple(titles), batch_model, 3)
        if preds:
            st.session_state.batch = pd.DataFrame({
                "titre": titles,
                "tag": [p[0][0] for p in preds],
                "confiance": [p[0][1] for p in preds],
                "alternatives": [", ".join(f"{t} ({q:.0%})" for t, q in p[1:]) for p in preds],
            })
            st.session_state.batch_model_used = batch_model

    if "batch" in st.session_state:
        df = st.session_state.batch
        used = st.session_state.batch_model_used
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "titre": st.column_config.TextColumn("Titre", width="medium"),
            "tag": st.column_config.TextColumn("Tag prédit"),
            "confiance": st.column_config.ProgressColumn(
                "Confiance", format="percent", min_value=0, max_value=1),
            "alternatives": st.column_config.TextColumn("Autres tags probables", width="medium"),
        })
        c1, c2, c3 = st.columns(3)
        c1.metric("Titres classés", len(df))
        c2.metric("Tags distincts", df["tag"].nunique())
        c3.metric("Confiance moyenne", f"{df['confiance'].mean():.0%}")

        counts = df["tag"].value_counts().rename_axis("tag").reset_index(name="titres")
        st.markdown("**Répartition des tags prédits**")
        st.altair_chart(hbar_chart(counts, "titres", "Titres", MODEL_COLORS[used], "d",
                                   counts["titres"].max() * 1.12), width="stretch")

        st.download_button("Télécharger le CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="predictions_tags.csv", mime="text/csv",
                           icon=":material/download:")

# --- Modèles
with tab_models:
    st.markdown(
        "Les modèles ont été entraînés sur `stackoverflow_posts.csv` : on garde le tag principal "
        "de chaque post et les **20 tags les plus fréquents** (~3 300 posts), avec un split "
        "train/test 80/20 stratifié. Les scores ci-dessous sont mesurés sur le jeu de test.")
    table = pd.DataFrame([{
        "Modèle": m["name"], "Type": m["kind"],
        "Disponible": "Oui" if m["available"] else "Non",
        "Accuracy": m["accuracy"], "F1 macro": m["f1_macro"], "F1 pondéré": m["f1_weighted"],
    } for m in models.values()])
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Accuracy": pct, "F1 macro": pct, "F1 pondéré": pct})
    st.caption("Le F1 macro donne le même poids à chaque tag : il pénalise un modèle qui "
               "néglige les tags rares. Sans GPU, BERT n'est pas déployé par défaut "
               "(~400 Mo + torch).")

    try:
        tag_list = fetch_tags(API_URL)
        st.markdown(f"**Les {len(tag_list)} tags reconnus**")
        st.markdown(" ".join(f":gray-badge[{t}]" for t in tag_list))
    except BackendError as e:
        st.caption(f"Liste des tags indisponible : {e}")
