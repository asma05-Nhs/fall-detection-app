# Rapport technique — Projet 15
## Téléassistance & détection de chutes pour personnes âgées

### 1. Objectif et contraintes

Surveiller l'activité quotidienne à domicile et déclencher une alerte adaptée en cas d'anomalie,
**sans intrusion visuelle directe**. Aucune image RGB n'est utilisée : le système ne manipule que
des cartes de profondeur Kinect transformées en silhouettes binaires 64×64. Aucun visage, vêtement
ou décor n'est conservé ni affiché.

Trois modèles sont enchaînés, conformément au sujet :

| Module | Rôle principal | Données d'entrée | Sortie |
|---|---|---|---|
| **CNN** (`cnn.py`) | classifier la posture de chaque image | silhouettes de profondeur UR Fall | 3 probabilités + embedding 64-D |
| **RNN** (`rnn.py`) | analyser le temps et la routine | embeddings CNN + CSV Daily Activity | posture lissée, déviations |
| **Random Forest** (`randomforest.py`) | décider de l'alerte | 11 features temporelles du RNN | `No Alert`, `Proches`, `SAMU` |

Le fichier `pipeline.py` relie les trois programmes et sert de backend à l'interface Streamlit
(`app.py`).

---

### 2. Jeux de données utilisés

#### 2.1 UR Fall Detection (caméra 0, profondeur)
- Source : <https://fenix.ur.edu.pl/mkepski/ds/uf.html>
- 30 séquences de chute (`fall-01` … `fall-30`) et 40 activités quotidiennes (`adl-01` … `adl-40`).
- Archives `*-cam0-d.zip` (PNG 16 bits 640×480) lues directement, sans extraction disque.
- Labels officiels `urfall-cam0-falls.csv` et `urfall-cam0-adls.csv` : `-1` = debout / activité,
  `0` = transition de chute, `1` = au sol.
- **11 508 images labellisées** après détection de silhouette.
- Découpage **par séquence entière** (jamais par image, pour éviter les fuites entre voisins) :
  50 séquences train / 10 validation / 10 test, stratifiées chutes vs ADL.

#### 2.2 Daily Activity Recognition (Kaggle / UCI HAR)
- `data/daily activity recognition/train.csv` : 7 352 fenêtres, 21 sujets.
- `data/daily activity recognition/test.csv` : 2 947 fenêtres, 9 sujets (sujets disjoints).
- 561 features capteurs + `subject` + `Activity` (6 classes : WALKING, WALKING_UPSTAIRS,
  WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING).
- Utilisé pour apprendre la **routine quotidienne** : le RNN prédit l'activité suivante à partir
  des 10 activités précédentes.

Aucune donnée extérieure à ces deux dossiers n'a été téléchargée.

---

### 3. Méthodes

#### 3.1 Préprocessing confidentialité (CNN)
1. lecture du PNG16, conversion en millimètres (`C = 6000` pour les chutes, `7000` pour les ADL) ;
2. réduction à 320 px de large par voisinage le plus proche ;
3. fond de scène = 80ᵉ percentile des profondeurs valides sur 30 images échantillonnées ;
4. masque = pixels **plus proches que le fond** d'au moins 120 mm, puis ouverture/fermeture
   morphologiques et conservation des plus grandes composantes ;
5. recadrage sur la personne, mise en carré avec marge de 8 %, redimensionnement 64×64.

Cette méthode évite le « ghosting » des approches par soustraction de fond RGB : une personne
couchée et immobile reste toujours plus proche que le fond.

#### 3.2 CNN de posture
- Architecture : 4 blocs `Conv2D(16/32/64/128) + BatchNorm + ReLU + MaxPool`,
  `GlobalAveragePooling`, couche `Dense(64)` nommée **embedding**, tête `Softmax(3)`.
- Augmentations : flip horizontal, translation 8 %, zoom 10 % (actives à l'entraînement seulement).
- Perte : entropie croisée avec poids de classes (la classe « falling » est sous-représentée).
- Early stopping sur le macro-F1 de validation ; meilleure époque = 5.
- Les masques sont enregistrés en 8 bits (0 = fond, 255 = personne) afin d'être lisibles
  aussi bien par le CNN que par l'interface (un masque 0/1 paraissait noir à l'affichage).

#### 3.3 RNN
- **Posture LSTM** : `LSTM(64) → Dropout(0.3) → Softmax(3)` sur des fenêtres de 10 embeddings
  consécutifs ; la prédiction est affectée à la dernière image de la fenêtre.
  La « déviation de posture » est la distance L1 entre probabilités CNN et RNN.
- **Routine LSTM** : `LSTM(32) → Dropout(0.2) → Softmax(6)` sur 10 activités one-hot ; cible =
  l'activité suivante. Le score de déviation vaut `1 − P(activité observée)`. Le seuil d'alerte
  est le 95ᵉ percentile des déviations calculées sur l'entraînement (0,356).

#### 3.4 Random Forest et niveau d'alerte
- 200 arbres, `max_depth = 6`, `min_samples_leaf = 10`, `class_weight = balanced`.
- 11 features : probabilités instantanées `falling`, `lying`, `not_lying` et statistiques glissantes
  (max chute sur 30, moyennes couché sur 10/30, vitesse de montée, `fall_then_lie`, etc.).
- Le couple (seuil, nombre de frames consécutives) est optimisé par GroupKFold 5 plis en
  regroupant par séquence : **seuil 0,7 pendant 5 frames**.
- Règle d'escalade : après la détection, si la probabilité `lying` reste > 0,5 sur les 30 images
  suivantes → **SAMU** (immobilité confirmée) ; sinon → **Proches**.
- Le score de déviation de routine est affiché dans l'interface comme contexte pour l'opérateur,
  mais il n'entre pas dans le Random Forest : un simple changement d'activité (marche → assis)
  ne doit pas déclencher d'alerte. Le décisionneur automatique s'appuie uniquement sur la
  preuve temporelle de chute / immobilité.

---

### 4. Résultats obtenus (séquences de test jamais vues)

| Modèle | Métrique | Valeur |
|---|---|---|
| CNN | accuracy (1 743 images) | **0,882** |
| CNN | macro-F1 | 0,822 |
| RNN posture | accuracy (1 648 fenêtres) | **0,867** |
| RNN posture | macro-F1 | 0,848 |
| RNN routine | accuracy (2 857 fenêtres, activité suivante) | **0,958** |
| Random Forest | décisions test | 4 chutes sur 4 détectées ; 2 ADL sur 6 sans alerte |

Détails :
- Le RNN améliore nettement le rappel de la classe « falling » (0,53 pour le CNN seul → 0,85).
- En validation croisée par séquence, le RF atteint F1 = 0,806 (25 détectées, 1 ratée,
  11 fausses alertes) avec le couple seuil 0,7 / 5 frames ; sur les 10 séquences de test,
  les 4 chutes sont détectées (3 *Proches*, 1 *SAMU*).
- Les fausses alertes concernent des ADL qui consistent à s'allonger ou à ramasser un objet
  (`adl-23`, `adl-30`, `adl-31`) : la silhouette seule ne distingue pas toujours une chute
  d'un coucher volontaire. Le seuil peut être relevé dans l'interface pour un fonctionnement
  plus conservateur (voir le simulateur de décision).
- Les trois features les plus importantes sont `not_lying` (0,279), `fall_then_lie` (0,152) et
  `falling_max30` (0,106) : le modèle confirme bien une transition chute puis immobilité.

Les matrices de confusion, courbes d'entraînement et rapports texte complets sont dans
`artifacts/cnn/`, `artifacts/rnn/` et `artifacts/rf/`.

---

### 5. Interface Streamlit

`streamlit run app.py` ouvre six onglets :

1. **Vue d'ensemble** : schéma de la chaîne, état des modèles, volumes de données, métriques clés.
2. **CNN — silhouettes** : aperçu des silhouettes, matrice de confusion, courbes, timelines par séquence.
3. **RNN — posture & routine** : comparaison CNN/RNN, déviations temporelles, activités HAR et scores.
4. **Random Forest — alerte** : configuration du seuil, importance des features, décisions par séquence.
5. **Démonstration** : analyse d'une séquence enregistrée ou d'un nouveau ZIP de profondeur
   (CNN → RNN → RF affichés étape par étape).
6. **Rapport** : le présent document et la structure du projet.

Les graphiques sont générés avec les sorties réelles des modèles ; aucune image RGB n'est affichée.

---

### 6. Reproduction

```bash
pip install -r requirements.txt
python pipeline.py run-all                 # CNN -> RNN -> RF
streamlit run app.py
```

Commandes individuelles :

```bash
python cnn.py inspect  --data "data/ur fall detection"
python cnn.py preview  --data "data/ur fall detection" --out artifacts/cnn
python cnn.py train    --data "data/ur fall detection" --out artifacts/cnn --epochs 15
python rnn.py train    --cnn artifacts/cnn --data "data/daily activity recognition" --out artifacts/rnn
python randomforest.py train --rnn artifacts/rnn --out artifacts/rf
python randomforest.py decide --probs artifacts/rnn/rnn_outputs.csv --sequence fall-01
```

---

### 7. Fichiers livrés

`cnn.py`, `rnn.py`, `randomforest.py`, `pipeline.py`, `app.py`, `requirements.txt`,
`README.md`, `rapport_technique.md` et les artifacts entraînés dans `artifacts/`.
Le modèle `rf_final.joblib` fourni initialement reste compatible et sert de repli.
