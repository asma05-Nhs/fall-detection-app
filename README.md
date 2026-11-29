# Projet 15 — Téléassistance & détection de chutes

Système de surveillance non intrusive : **silhouettes de profondeur → CNN → RNN → Random Forest**
avec interface Streamlit.

## Fichiers

| Fichier | Description |
|---|---|
| `cnn.py` | Préprocessing des cartes de profondeur UR Fall, CNN 3 classes, embeddings 64-D, métriques |
| `rnn.py` | LSTM de posture (10 images) + LSTM de routine (6 activités HAR), scores de déviation |
| `randomforest.py` | Features temporelles, optimisation du seuil, décision `No Alert` / `Proches` / `SAMU` |
| `pipeline.py` | Liaison des trois modèles (`run-all`) et API utilisée par l'interface |
| `app.py` | Interface Streamlit (6 onglets, démonstration sur ZIP de profondeur) |
| `rapport_technique.md` | Mini Rapport|
| `requirements.txt` | Dépendances Python |
| `artifacts/` | Modèles, rapports, décisions et features générés (déjà entraînés ici) |
| `data/` | UR Fall (profondeur + labels) et Daily Activity Recognition (CSV HAR) | (pas valable dans github car il sont 6.9GB)

## Démarrage rapide

```bash
pip install -r requirements.txt
streamlit run app.py
```

Les modèles sont déjà présents dans `artifacts/`. Pour les ré-entraîner tous :

```bash
python pipeline.py run-all
```

ou individuellement :

```bash
python cnn.py train --data "data/ur fall detection" --out artifacts/cnn --epochs 15
python rnn.py train --cnn artifacts/cnn --data "data/daily activity recognition" --out artifacts/rnn
python randomforest.py train --rnn artifacts/rnn --out artifacts/rf
```

## Résultats résumés

- CNN : accuracy **0,882** sur 10 séquences de test jamais vues.
- RNN posture : accuracy **0,867** (rappel chute 0,85 contre 0,53 pour le CNN seul).
- RNN routine : accuracy **0,958** sur la prédiction de l'activité suivante (HAR test).
- RF : 4 chutes sur 4 détectées sur le test (3 *Proches*, 1 *SAMU*) ; F1 CV = 0,806.
