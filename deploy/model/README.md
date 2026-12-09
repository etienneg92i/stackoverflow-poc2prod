---
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: google-bert/bert-base-uncased
tags:
  - stackoverflow
  - tag-prediction
widget:
  - text: How to parse JSON in Python?
  - text: jQuery click event fires twice
---

# BERT fine-tuné pour prédire le tag d'une question StackOverflow

`bert-base-uncased` fine-tuné pour prédire le **tag principal** d'une question StackOverflow à
partir de son **titre**, parmi les 20 tags les plus fréquents du jeu de données
(`.net`, `android`, `asp.net`, `c#`, `java`, `javascript`, `jquery`, `python`, `sql`, …).

## Entraînement

- Données : ~3 300 questions (tag principal, 20 tags les plus fréquents), split train/test
  80/20 stratifié.
- 6 epochs, poids par classe pour compenser le déséquilibre des tags, titres tronqués à 48 tokens.

## Résultats sur le jeu de test

| Modèle | Accuracy | F1 macro |
|---|---|---|
| TF-IDF + régression logistique | 0.60 | 0.54 |
| **Ce modèle (BERT)** | 0.57 | 0.53 |

## Utilisation

```python
from transformers import pipeline

clf = pipeline("text-classification", model="etienneg92i/stackoverflow-tagger-bert", top_k=3)
clf("How to parse JSON in Python?")
```

Servi par l'API [etienneg92i/stackoverflow-tagger-api](https://huggingface.co/spaces/etienneg92i/stackoverflow-tagger-api).
Code : [github.com/etienneg92i/stackoverflow-poc2prod](https://github.com/etienneg92i/stackoverflow-poc2prod).
