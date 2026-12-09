"""Assemble le Space statique : l'app Streamlit exécutée dans le navigateur par stlite (Pyodide).

    python deploy/build_static.py          # -> dist/space/  (servir avec python -m http.server)

Aucun serveur : le navigateur du visiteur télécharge Python (WebAssembly), Streamlit, numpy,
pandas, puis le code et le modèle baseline en version numpy (models/baseline_portable.npz).
BERT (PyTorch) ne peut pas tourner ainsi : il reste servi par l'API.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "space"
STLITE_VERSION = "1.13.0"
STLITE = f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE_VERSION}/build"

# Fichiers chargés dans le système de fichiers virtuel de Pyodide. Seulement ce qui tourne
# sans scikit-learn : src/data.py et src/api.py ne sont pas nécessaires à l'app.
FILES = [
    "streamlit_app.py",
    ".streamlit/config.toml",
    "assets/style.css",
    "src/__init__.py",
    "src/paths.py",
    "src/portable.py",
    "src/predict.py",
    "src/registry.py",
    "models/baseline_portable.npz",
    "models/baseline_metrics.json",
    "models/bert_metrics.json",
]

INDEX = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
  <title>StackOverflow Tag Predictor</title>
  <meta name="description" content="Prédit le tag principal d'une question StackOverflow à partir de son titre. Streamlit exécuté dans le navigateur.">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect width='24' height='24' rx='6' fill='%23e8590c'/><path d='M18 12.6 12.6 18a1.5 1.5 0 0 1-2.1 0L5 12.5V5h7.5l5.5 5.5a1.5 1.5 0 0 1 0 2.1z' fill='none' stroke='white' stroke-width='1.8'/></svg>">
  <link rel="stylesheet" href="{stlite}/stlite.css">
  <style>
    html, body {{ margin: 0; background: #fafafb; }}
    #boot {{ min-height: 100vh; display: grid; place-items: center; font: 15px/1.5 Inter, system-ui, sans-serif; color: #52525b; }}
    #boot b {{ display: block; color: #1d1d1f; font-size: 1.15rem; margin-bottom: .3rem; }}
    #boot .bar {{ width: 220px; height: 4px; border-radius: 4px; background: #ececf1; overflow: hidden; margin: 1rem auto 0; }}
    #boot .bar i {{ display: block; width: 40%; height: 100%; background: #e8590c; border-radius: 4px; animation: slide 1.2s ease-in-out infinite; }}
    @keyframes slide {{ 0% {{ transform: translateX(-100%); }} 100% {{ transform: translateX(260%); }} }}
  </style>
</head>
<body>
  <!-- Le message de chargement est remplacé par l'app dès que Streamlit est rendu. -->
  <div id="root"><div id="boot"><div style="text-align:center">
    <b>StackOverflow Tag Predictor</b>
    Chargement de Python dans votre navigateur… (~20 s la première fois)
    <div class="bar"><i></i></div>
  </div></div></div>
  <script type="module">
    import {{ mount }} from "{stlite}/stlite.js";
    const files = Object.fromEntries({files}.map((p) => [p, {{ url: "./" + p }}]));
    mount({{ entrypoint: "streamlit_app.py", requirements: [], files }}, document.getElementById("root"));
  </script>
</body>
</html>
"""


def build(out: Path = OUT) -> Path:
    # On écrase les fichiers sans supprimer le dossier (il peut être servi pendant le build).
    keep = {out / rel for rel in FILES} | {out / "index.html", out / "README.md"}
    for old in (p for p in out.rglob("*") if p.is_file() and p not in keep):
        old.unlink()
    for rel in FILES:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"fichier manquant : {rel}"
                             + (" (lancer python -m src.portable)" if rel.endswith(".npz") else ""))
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / rel)
    (out / "index.html").write_text(
        INDEX.format(stlite=STLITE, files=json.dumps(FILES)), encoding="utf-8")
    shutil.copy2(ROOT / "deploy" / "space" / "README.md", out / "README.md")
    return out


if __name__ == "__main__":
    out = build()
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out} : {len(FILES) + 2} fichiers, {size / 1e6:.1f} Mo")
