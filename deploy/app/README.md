---
title: StackOverflow Tag Predictor
emoji: 🏷️
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
short_description: Prédit le tag d'une question StackOverflow
---

# StackOverflow Tag Predictor

Interface Streamlit : on tape le titre d'une question StackOverflow, l'app prédit son tag
principal parmi les 20 plus fréquents et compare deux modèles (TF-IDF + régression logistique,
BERT fine-tuné). Classement par lot (texte ou CSV) avec export.

Les prédictions sont faites par l'API
[etienneg92i/stackoverflow-tagger-api](https://huggingface.co/spaces/etienneg92i/stackoverflow-tagger-api).
Si elle ne répond pas, l'app utilise le modèle TF-IDF qu'elle embarque.

Code : [github.com/etienneg92i/stackoverflow-poc2prod](https://github.com/etienneg92i/stackoverflow-poc2prod).
