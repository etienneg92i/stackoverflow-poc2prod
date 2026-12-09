---
title: StackOverflow Tag Predictor
emoji: 🏷️
colorFrom: yellow
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Prédit le tag d'une question StackOverflow
---

# StackOverflow Tag Predictor

On tape le titre d'une question StackOverflow, l'app prédit son tag principal parmi les 20 plus
fréquents, avec la probabilité de chaque tag. Classement par lot (texte ou CSV) avec export.

**Tout tourne dans votre navigateur** : l'app Streamlit est exécutée par
[stlite](https://github.com/whitphx/stlite) (Python compilé en WebAssembly), sans serveur.
Le modèle est un TF-IDF + régression logistique, réimplémenté en numpy pour se passer de
scikit-learn dans le navigateur (prédictions identiques à l'original).

Le BERT fine-tuné du projet est publié sur
[etienneg92i/stackoverflow-tagger-bert](https://huggingface.co/etienneg92i/stackoverflow-tagger-bert).
Code : [github.com/etienneg92i/stackoverflow-poc2prod](https://github.com/etienneg92i/stackoverflow-poc2prod).
