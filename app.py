#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py -- interface Streamlit du projet 15 (Téléassistance & détection de chutes).

L'interface montre CE QUE FAIT CHAQUE MODÈLE et CE DONT IL A BESOIN :
  - CNN     : silhouettes de profondeur -> posture par image (confidentialité préservée)
  - RNN     : fenêtres temporelles (posture lissée) + routine quotidienne (HAR)
  - RF      : décision No Alert / Proches / SAMU

Lancement :
    streamlit run app.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pipeline import Pipeline, ROOT
import randomforest as rf

st.set_page_config(page_title="Téléassistance — Détection de chutes", page_icon="🛡️", layout="wide")

CLASSES = ["not_lying", "falling", "lying"]
LEVEL_COLORS = {"No Alert": "success", "Proches": "warning", "SAMU": "error"}


@st.cache_resource(show_spinner=False)
def get_pipeline() -> Pipeline:
    return Pipeline()


@st.cache_data(show_spinner=False)
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def badge(text: str, level: str) -> None:
    getattr(st, LEVEL_COLORS.get(level, "info"))(f"**Décision : {text}**")


def show_image(path: Path, caption: str, width: int | str = "stretch"):
    if path.exists():
        st.image(str(path), caption=caption, width=width)


def timeline_from_csv(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "CNN chute": df["cnn_falling"].to_numpy(), "CNN couché": df["cnn_lying"].to_numpy(),
        "RNN chute": df["falling"].to_numpy(), "RNN couché": df["lying"].to_numpy(),
        "RNN déviation": df["deviation"].to_numpy(),
    }, index=df["frame"].to_numpy())


def silhouette_image(arr) -> Image.Image:
    """Affichage robuste : met à l'échelle les masques 0/1 ou 0/255 en RGB visible."""
    a = np.asarray(arr)
    if a.dtype != np.uint8 or a.max() <= 1:
        a = (a.astype(np.float32) * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a, mode="L").convert("RGB")


def silhouettes_of(seq: str, n: int = 12):
    caches = sorted((ROOT / "artifacts" / "cnn" / "cache").glob("silhouettes_*.npz"))
    if not caches:
        return []
    z = np.load(caches[-1], allow_pickle=False)
    idx = np.where(z["seq"].astype(str) == seq)[0]
    if len(idx) == 0:
        return []
    picks = idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)]
    return [silhouette_image(z["X"][i]) for i in picks]


# --------------------------------------------------------------------------- #
pipe = get_pipeline()
status = pipe.ready()
metrics = pipe.metrics()
ready_all = all(status.values())

st.title("🛡️ Téléassistance & détection de chutes")
st.caption("Projet 15 — surveillance non intrusive : silhouettes de profondeur, RNN temporels "
           "et décision d'alerte Random Forest.")

with st.sidebar:
    st.header("État du système")
    for name, ok in status.items():
        st.write(f"{'✅' if ok else '⚠️'} **{name}** : {'prêt' if ok else 'à entraîner'}")
    st.divider()
    st.write("Données disponibles :")
    for k, v in pipe.datasets().items():
        st.write(f"- {k} : **{v}**")
    st.divider()
    st.caption("Lancez `python pipeline.py run-all` pour entraîner les modèles manquants.")

if not ready_all:
    st.warning("Certains modèles ne sont pas encore entraînés. Les pages correspondantes "
               "afficheront les instructions de génération.")

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🧭 Vue d'ensemble", "🧠 CNN — silhouettes", "⏱️ RNN — posture & routine",
    "🌲 Random Forest — alerte", "🎬 Démonstration", "📄 Rapport",
])

# --------------------------------------------------------------------------- #
with tab0:
    st.subheader("Chaîne de décision")
    st.markdown(
        """
        ```
        Caméra de profondeur (Kinect, caméra 0)
              │  aucun RGB conservé, aucun visage visible
              ▼
        [CNN] silhouette 64×64  ──►  posture par image (not_lying / falling / lying)
              │                     + embedding 64-D
              ▼
        [RNN] LSTM 10 images    ──►  posture lissée + déviation temporelle
        [RNN] LSTM 10 activités ──►  routine quotidienne (6 activités HAR) + déviation
              ▼
        [Random Forest] 11 features ──►  No Alert  |  Proches  |  SAMU
        ```
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("CNN — accuracy (test)", f"{metrics['cnn'].get('test_report', {}).get('accuracy', 0):.3f}"
              if metrics["cnn"].get("test_report") else "—")
    pr = metrics["rnn"].get("posture", {})
    ro = metrics["rnn"].get("routine", {})
    c2.metric("RNN posture — accuracy", f"{pr.get('test_accuracy', 0):.3f}" if pr else "—")
    c3.metric("RNN routine — accuracy", f"{ro.get('test_accuracy', 0):.3f}" if ro else "—")
    st.markdown("**Rôle de chaque module**")
    st.write("- **CNN** : transforme la profondeur en silhouette anonyme et reconnaît la posture de chaque image.")
    st.write("- **RNN** : corrige les erreurs isolées du CNN grâce au temps et apprend la routine (marche, assis, debout, couché…).")
    st.write("- **Random Forest** : agrège les 11 indicateurs temporels et choisit le niveau d'alerte, avec confirmation d'immobilité pour le SAMU.")
    if status["Random Forest"]:
        dec = pipe.rf_decisions()
        if dec is not None:
            st.subheader("Répartition des décisions (séquences de test)")
            st.bar_chart(dec["niveau"].value_counts())

# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("CNN — classification de silhouettes")
    st.markdown("**Entrée nécessaire :** cartes de profondeur `*-cam0-d.zip` + labels `urfall-cam0-*.csv`. "
                "**Sortie :** posture par image, embedding 64-D, métriques.")
    show_image(ROOT / "artifacts" / "cnn" / "preview.png",
               "Haut = profondeur anonymisée, bas = silhouette 64×64 vue par le CNN", width=900)
    c1, c2 = st.columns(2)
    with c1:
        show_image(ROOT / "artifacts" / "cnn" / "confusion_matrix.png", "Matrice de confusion — test")
    with c2:
        show_image(ROOT / "artifacts" / "cnn" / "training_curves.png", "Courbes d'entraînement")
    rep = (ROOT / "artifacts" / "cnn" / "test_report.txt")
    if rep.exists():
        with st.expander("Rapport de classification CNN (texte)"):
            st.code(rep.read_text(), language="text")
    seqs = pipe.sequences("test") or pipe.sequences()
    if seqs:
        seq = st.selectbox("Choisir une séquence", seqs, key="cnn_seq")
        imgs = silhouettes_of(seq)
        if imgs:
            st.image(imgs, width=96, caption=[f"image {i+1}" for i in range(len(imgs))])
        df = read_csv(str(ROOT / "artifacts" / "cnn" / "frame_predictions.csv"))
        g = df[df.sequence == seq].sort_values("frame")
        st.line_chart(pd.DataFrame({"not_lying": g.p_not_lying.to_numpy(),
                                    "falling": g.p_falling.to_numpy(),
                                    "lying": g.p_lying.to_numpy()}, index=g.frame.to_numpy()))
        st.caption("Le CNN travaille image par image ; les transitions bruitées seront lissées par le RNN.")

# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("RNN — analyse temporelle et routine")
    st.markdown("**Entrée nécessaire :** `embeddings.npz` + `frame_predictions.csv` (CNN) et les CSV HAR "
                "(`train.csv`, `test.csv`). **Sortie :** probabilités temporelles, score de déviation, modèle de routine.")
    sub1, sub2 = st.tabs(["Posture LSTM", "Routine quotidienne (HAR)"])
    with sub1:
        if pr:
            st.metric("Accuracy test", f"{pr.get('test_accuracy', 0):.3f}")
            st.metric("Macro-F1 test", f"{pr.get('test_macro_f1', 0):.3f}")
        rp = ROOT / "artifacts" / "rnn" / "posture_test_report.txt"
        if rp.exists():
            with st.expander("Rapport RNN posture"):
                st.code(rp.read_text(), language="text")
        seqs = pipe.sequences("test") or pipe.sequences()
        if seqs:
            seq = st.selectbox("Séquence", seqs, key="rnn_seq")
            g = read_csv(str(ROOT / "artifacts" / "rnn" / "rnn_outputs.csv"))
            g = g[g.sequence == seq].sort_values("frame")
            st.line_chart(timeline_from_csv(g))
            st.caption("« RNN déviation » = écart L1 entre CNN et RNN : une valeur élevée signale un changement de posture.")
    with sub2:
        if ro:
            cc = st.columns(3)
            cc[0].metric("Accuracy (activité suivante)", f"{ro.get('test_accuracy', 0):.3f}")
            cc[1].metric("Seuil de déviation (p95 train)", f"{ro.get('deviation_threshold_p95', 0):.3f}")
            cc[2].metric("Taux déviant (test)", f"{ro.get('deviant_rate_test', 0):.1%}")
        scores = pipe.routine()
        if scores is not None:
            st.line_chart(scores["deviation"].head(250), width="stretch")
            st.bar_chart(scores["activity"].value_counts())
            st.dataframe(scores.head(12), width="stretch")
        rt = ROOT / "artifacts" / "rnn" / "routine_test_report.txt"
        if rt.exists():
            with st.expander("Rapport RNN routine"):
                st.code(rt.read_text(), language="text")
        st.caption("Une déviation = probabilité faible accordée à l'activité réellement observée. "
                   "Le seuil est le 95e percentile des déviations vues pendant l'entraînement.")

# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Random Forest — décision d'alerte")
    st.markdown("**Entrée nécessaire :** `rnn_outputs.csv` (probabilités falling/lying/not_lying). "
                "**Sortie :** niveau d'alerte par séquence et importance des features.")
    st.caption("Le score de routine est affiché dans l'onglet précédent à titre contextuel ; "
               "il ne déclenche pas d'alerte afin d'éviter les fausses alertes lors d'un changement d'activité normal.")
    rf_metrics = metrics["rf"]
    if rf_metrics:
        cfg = rf_metrics.get("config", {})
        st.info(f"Seuil = **{cfg.get('seuil')}** pendant **{cfg.get('n_consecutif')}** frames consécutives. "
                f"Une alerte suivie d'une forte immobilité (`lying`) devient **SAMU**, sinon **Proches**.")
    dec = pipe.rf_decisions()
    if dec is not None:
        st.dataframe(dec, width="stretch")
        st.subheader("Matrice (vraie chute × alerte)")
        st.bar_chart(dec.groupby(["vraie_chute", "niveau"]).size().unstack(fill_value=0))
    imp = pipe.feature_importances()
    if imp is not None:
        st.subheader("Importance des 11 features")
        st.bar_chart(imp)
    seqs = pipe.sequences("test") or pipe.sequences()
    if seqs:
        seq = st.selectbox("Tester une séquence enregistrée", seqs, key="rf_seq")
        r = pipe.stored_sequence(seq)
        if r:
            d = r["decision"]
            badge(d["niveau"], d["niveau"])
            st.write(f"Probabilité maximale du RF : **{d['proba_max']:.3f}** — "
                     f"frames au-dessus du seuil : **{d['frames_au_dessus_du_seuil']}**/{len(r['frames'])}")
            st.caption("Règle d'escalade : si la personne reste couchée après la détection, le SAMU est prévenu ; "
                       "sinon, les proches sont alertés.")
            st.divider()
            st.write("**Simulateur de décision** (voir l'effet du seuil et du nombre de frames)")
            s1, s2 = st.columns(2)
            cfg_seuil, cfg_n = rf.decision_config(ROOT / "artifacts" / "rf" / "rf_model.joblib")
            seuil = s1.slider("Seuil de probabilité", 0.3, 0.95, cfg_seuil, 0.05, key="rf_seuil")
            ncons = s2.slider("Frames consécutives", 3, 20, cfg_n, 1, key="rf_n")
            custom = rf.predict_sequence(r["rnn"][:, [1, 2, 0]], r["rnn"][:, 2],
                                         ROOT / "artifacts" / "rf" / "rf_model.joblib",
                                         seuil, ncons)
            badge(custom["niveau"], custom["niveau"])
            st.caption(f"Avec seuil={seuil} et N={ncons}, la probabilité max est "
                       f"{custom['proba_max']:.3f}.")

# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("Démonstration")
    mode = st.radio("Source", ["Séquence enregistrée", "Nouvelle séquence (ZIP depth)"], horizontal=True)
    if mode == "Séquence enregistrée":
        seqs = pipe.sequences()
        if seqs:
            seq = st.selectbox("Séquence UR Fall", seqs, key="demo_seq")
            r = pipe.stored_sequence(seq)
            if r:
                badge(r["decision"]["niveau"], r["decision"]["niveau"])
                g = pd.DataFrame({"CNN chute": r["cnn"][:, 1], "CNN couché": r["cnn"][:, 2],
                                  "RNN chute": r["rnn"][:, 1], "RNN couché": r["rnn"][:, 2]},
                                 index=r["frames"])
                st.line_chart(g)
                imgs = silhouettes_of(seq)
                if imgs:
                    st.image(imgs, width=80)
    else:
        st.info("Déposez une archive `fall-XX-cam0-d.zip` ou `adl-XX-cam0-d.zip` "
                "(images de profondeur uniquement — aucune image RGB n'est traitée).")
        up = st.file_uploader("Archive ZIP", type=["zip"])
        if up is not None and status["CNN"]:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / up.name
                p.write_bytes(up.getbuffer())
                with st.spinner("Analyse CNN → RNN → Random Forest…"):
                    try:
                        res = pipe.analyze_depth(p)
                    except Exception as exc:  # montre l'erreur sans casser l'app
                        st.error(f"Analyse impossible : {exc}")
                    else:
                        badge(res["decision"]["niveau"], res["decision"]["niveau"])
                        st.write(f"{res['n_frames']} images analysées, "
                                 f"{res['n_silhouettes']} silhouettes détectées.")
                        st.image([silhouette_image(x) for x in res["silhouettes"]], width=70)
                        st.line_chart(pd.DataFrame({
                            "CNN chute": res["cnn"][:, 1], "CNN couché": res["cnn"][:, 2],
                            "RNN chute": res["rnn"][:, 1], "RNN couché": res["rnn"][:, 2],
                        }, index=res["frames"]))
        elif up is not None:
            st.warning("Entraînez d'abord le CNN (`python pipeline.py run-all`).")

# --------------------------------------------------------------------------- #
with tab5:
    st.subheader("Rapport technique et fichiers")
    rp = ROOT / "rapport_technique.md"
    if rp.exists():
        st.markdown(rp.read_text(encoding="utf-8"))
    else:
        st.warning("rapport_technique.md est absent.")
    with st.expander("Structure du projet"):
        st.code("\n".join(sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                                 if p.is_file() and "cache" not in p.parts
                                 and "data" not in p.parts)), language="text")
