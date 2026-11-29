#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rnn.py -- réseaux récurrents du projet 15.

Deux RNN complémentaires :

1) **Posture LSTM** : lisse temporellement les embeddings du CNN.
   Entrée : 10 images consécutives (embedding 64-D) -> probabilités
   ``not_lying / falling / lying`` pour la dernière image.
   Sortie : ``rnn_outputs.csv``, utilisé directement par ``randomforest.py``.
   Une « déviation de posture » est aussi calculée : écart L1 entre les
   probabilités CNN et les probabilités RNN.

2) **Routine LSTM** : modélise la routine quotidienne à partir du dataset Kaggle
   « Daily Activity Recognition » (UCI HAR : 6 activités).
   Entrée : 10 activités consécutives (one-hot) -> activité suivante.
   La déviation vaut ``1 - P(activité observée)``. Un seuil appris sur
   l'entraînement (quantile 95) signale les transitions inhabituelles.
   Sortie : ``routine_scores.csv``, affiché dans l'interface Streamlit.

Sous-commandes :
    python rnn.py train --cnn artifacts/cnn --data "data/daily activity recognition" --out artifacts/rnn
    python rnn.py predict-posture --model artifacts/rnn/posture_lstm.keras --embeddings artifacts/cnn/embeddings.npz
    python rnn.py score-routine --model artifacts/rnn/routine_lstm.keras --csv ".../test.csv"

Dépendances : numpy, pandas, scikit-learn, tensorflow (+ keras).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CNN_CLASSES = ["not_lying", "falling", "lying"]           # ordre du CNN / RNN posture
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
              "SITTING", "STANDING", "LAYING"]
WINDOW = 10


def _tf():
    try:
        import tensorflow as tf
    except ImportError:
        sys.exit("TensorFlow est requis (pip install tensorflow keras).")
    return tf


def one_hot(ids: np.ndarray, n: int = 6) -> np.ndarray:
    out = np.zeros((len(ids), n), np.float32)
    out[np.arange(len(ids)), ids] = 1.0
    return out


# --------------------------------------------------------------------------- #
# 1. RNN de posture
# --------------------------------------------------------------------------- #
def load_cnn_outputs(cnn_dir: Path):
    df = pd.read_csv(cnn_dir / "frame_predictions.csv")
    z = np.load(cnn_dir / "embeddings.npz", allow_pickle=False)
    emb = pd.DataFrame({
        "sequence": z["sequence"].astype(str),
        "frame": z["frame"].astype(int),
        "split": z["split"].astype(str),
        "embedding": list(z["embeddings"].astype(np.float32)),
    })
    merged = emb.merge(df[["sequence", "frame", "split", "true_class",
                           "p_not_lying", "p_falling", "p_lying"]],
                       on=["sequence", "frame", "split"], how="inner", validate="one_to_one")
    return merged.sort_values(["sequence", "frame"]).reset_index(drop=True)


def make_windows(df: pd.DataFrame, window: int = WINDOW):
    X, y, meta = [], [], []
    for (seq, split), g in df.groupby(["sequence", "split"], sort=False):
        g = g.sort_values("frame")
        E = np.stack(g["embedding"].to_numpy())
        fr = g["frame"].to_numpy()
        labs = g["true_class"].to_numpy()
        for i in range(len(g) - window + 1):
            if not np.all(np.diff(fr[i:i + window]) == 1):
                continue
            X.append(E[i:i + window])
            y.append(CNN_CLASSES.index(labs[i + window - 1]))
            meta.append((seq, split, int(fr[i + window - 1])))
    return np.asarray(X, np.float32), np.asarray(y, np.int64), meta


def make_posture_model(window: int = WINDOW, dim: int = 64):
    tf = _tf()
    model = tf.keras.Sequential([
        tf.keras.layers.Input((window, dim)),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(CNN_CLASSES), activation="softmax", name="posture"),
    ], name="posture_lstm")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_posture(df: pd.DataFrame, out: Path, epochs: int, batch: int):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    tf = _tf()
    X, y, meta = make_windows(df)
    if len(X) == 0:
        sys.exit("[rnn] aucune fenêtre temporelle exploitable (vérifiez embeddings.npz)")
    splits = np.array([m[1] for m in meta])
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "val")[0]
    te = np.where(splits == "test")[0]
    print(f"[rnn] posture: train={len(tr)} val={len(va)} test={len(te)} fenêtres")
    if len(tr) == 0 or len(va) == 0:
        sys.exit("[rnn] pas assez de fenêtres pour train/val")

    counts = np.bincount(y[tr], minlength=3).astype(float)
    w = np.minimum(counts.sum() / (3 * np.maximum(counts, 1)), 5.0)
    model = make_posture_model()
    cb = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), sample_weight=w[y[tr]],
              epochs=epochs, batch_size=batch, callbacks=[cb], verbose=0)
    model.save(out / "posture_lstm.keras")

    P = model.predict(X[te], batch_size=256, verbose=0) if len(te) else np.zeros((0, 3))
    report = {}
    if len(te):
        yp = P.argmax(1)
        txt = classification_report(y[te], yp, labels=[0, 1, 2], target_names=CNN_CLASSES,
                                    zero_division=0)
        cm = confusion_matrix(y[te], yp, labels=[0, 1, 2])
        (out / "posture_test_report.txt").write_text(txt + "\n" + str(cm) + "\n")
        report = {"test_report": classification_report(y[te], yp, labels=[0, 1, 2],
                                                       target_names=CNN_CLASSES, zero_division=0,
                                                       output_dict=True),
                  "test_accuracy": float((yp == y[te]).mean()),
                  "test_macro_f1": float(f1_score(y[te], yp, average="macro", zero_division=0)),
                  "confusion_matrix": cm.tolist()}
        print("\n=== RNN posture — test ===\n" + txt)
    return model, report


def predict_posture_per_frame(model, df: pd.DataFrame, cnn_dir: Path, out: Path) -> pd.DataFrame:
    """Remplit une probabilité RNN pour chaque image (les 9 premières d'une séquence
    reprennent la probabilité CNN faute de fenêtre complète)."""
    rows = []
    for (seq, split), g in df.groupby(["sequence", "split"], sort=False):
        g = g.sort_values("frame")
        E = np.stack(g["embedding"].to_numpy())
        fr = g["frame"].to_numpy()
        P = g[["p_not_lying", "p_falling", "p_lying"]].to_numpy(np.float32)
        R = P.copy()
        idxs = [i for i in range(len(g) - WINDOW + 1)
                if np.all(np.diff(fr[i:i + WINDOW]) == 1)]
        if idxs:
            pred = model.predict(np.stack([E[i:i + WINDOW] for i in idxs]),
                                 batch_size=256, verbose=0)
            for i, p in zip(idxs, pred):
                R[i + WINDOW - 1] = p
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append({
                "sequence": seq, "split": split, "frame": int(fr[i]),
                "true_class": r["true_class"],
                "cnn_not_lying": float(P[i, 0]), "cnn_falling": float(P[i, 1]),
                "cnn_lying": float(P[i, 2]),
                "not_lying": float(R[i, 0]), "falling": float(R[i, 1]), "lying": float(R[i, 2]),
                "pred_class": CNN_CLASSES[int(R[i].argmax())],
                "deviation": float(np.abs(R[i] - P[i]).sum()),
            })
    res = pd.DataFrame(rows).sort_values(["sequence", "frame"]).reset_index(drop=True)
    res.to_csv(out / "rnn_outputs.csv", index=False, float_format="%.5f")
    return res


# --------------------------------------------------------------------------- #
# 2. RNN de routine (Kaggle / UCI HAR)
# --------------------------------------------------------------------------- #
def load_har(data_dir: Path):
    def one(file):
        d = pd.read_csv(Path(data_dir) / file)
        ids = d["Activity"].map({a: i for i, a in enumerate(ACTIVITIES)}).to_numpy(np.int64)
        return d, ids
    return one("train.csv"), one("test.csv")


def make_routine_windows(ids: np.ndarray, subjects: np.ndarray, window: int = WINDOW):
    X, y, meta = [], [], []
    for subj in np.unique(subjects):
        pos = np.where(subjects == subj)[0]
        a = ids[pos]
        for i in range(len(a) - window):
            X.append(one_hot(a[i:i + window]))
            y.append(a[i + window])
            meta.append((int(subj), int(pos[i + window])))
    return np.asarray(X, np.float32), np.asarray(y, np.int64), meta


def make_routine_model(window: int = WINDOW):
    tf = _tf()
    model = tf.keras.Sequential([
        tf.keras.layers.Input((window, len(ACTIVITIES))),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(ACTIVITIES), activation="softmax", name="next_activity"),
    ], name="routine_lstm")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_routine(data_dir: Path, out: Path, epochs: int, batch: int):
    from sklearn.metrics import classification_report, accuracy_score
    (tr_df, tr_ids), (te_df, te_ids) = load_har(data_dir)
    Xtr, ytr, _ = make_routine_windows(tr_ids, tr_df["subject"].to_numpy())
    Xte, yte, meta = make_routine_windows(te_ids, te_df["subject"].to_numpy())
    print(f"[rnn] routine: train={len(Xtr)} test={len(Xte)} fenêtres (6 activités)")
    model = make_routine_model()
    model.fit(Xtr, ytr, validation_split=0.1, epochs=epochs, batch_size=batch,
              callbacks=[_tf().keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                             restore_best_weights=True)],
              verbose=0)
    model.save(out / "routine_lstm.keras")

    P = model.predict(Xtr, batch_size=512, verbose=0)
    dev_tr = 1 - P[np.arange(len(ytr)), ytr]
    threshold = float(np.quantile(dev_tr, 0.95))
    Pte = model.predict(Xte, batch_size=512, verbose=0)
    dev_te = 1 - Pte[np.arange(len(yte)), yte]

    rows = []
    for (subj, pos), obs, dev, probs in zip(meta, yte, dev_te, Pte):
        rows.append({"split": "test", "subject": subj, "row": pos,
                     "activity": ACTIVITIES[te_ids[pos - WINDOW]], "next_activity": ACTIVITIES[obs],
                     "p_next": float(probs[obs]), "deviation": float(dev),
                     "deviant": bool(dev > threshold)})
    pd.DataFrame(rows).to_csv(out / "routine_scores.csv", index=False, float_format="%.5f")

    yp = Pte.argmax(1)
    txt = classification_report(yte, yp, labels=range(6), target_names=ACTIVITIES, zero_division=0)
    (out / "routine_test_report.txt").write_text(txt)
    print("\n=== RNN routine — test (activité suivante) ===\n" + txt)
    rep = {"test_accuracy": float(accuracy_score(yte, yp)),
           "test_report": classification_report(yte, yp, labels=range(6),
                                                target_names=ACTIVITIES, zero_division=0,
                                                output_dict=True),
           "deviation_threshold_p95": threshold,
           "deviant_rate_test": float((dev_te > threshold).mean()),
           "n_train_windows": int(len(Xtr)), "n_test_windows": int(len(Xte))}
    return rep


def score_routine(model_path: Path, csv_path: Path, out: Path):
    d = pd.read_csv(csv_path)
    ids = d["Activity"].map({a: i for i, a in enumerate(ACTIVITIES)}).to_numpy(np.int64)
    X, y, meta = make_routine_windows(ids, d["subject"].to_numpy())
    tf = _tf()
    model = tf.keras.models.load_model(model_path)
    P = model.predict(X, batch_size=512, verbose=0)
    dev = 1 - P[np.arange(len(y)), y]
    df = pd.DataFrame({"subject": [m[0] for m in meta], "row": [m[1] for m in meta],
                       "activity": [ACTIVITIES[ids[m[1] - WINDOW]] for m in meta],
                       "next_activity": [ACTIVITIES[t] for t in y],
                       "p_next": P[np.arange(len(y)), y], "deviation": dev})
    target = out / "routine_custom_scores.csv"
    df.to_csv(target, index=False, float_format="%.5f")
    print(f"[rnn] {len(df)} fenêtres scorées -> {target}")
    return df


# --------------------------------------------------------------------------- #
def cmd_train(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_cnn_outputs(Path(args.cnn))
    _, posture_rep = train_posture(df, out, args.epochs, args.batch)
    pred = predict_posture_per_frame(_tf().keras.models.load_model(out / "posture_lstm.keras"),
                                     df, Path(args.cnn), out)
    routine_rep = train_routine(Path(args.data), out, args.epochs, args.batch)
    metrics = {"posture": posture_rep, "routine": routine_rep,
               "config": {"window": WINDOW, "cnn_classes": CNN_CLASSES,
                          "activities": ACTIVITIES, "epochs": args.epochs}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\n[rnn] terminé ({len(pred)} images scorées). Résultats dans {out.resolve()}")
    return 0


def cmd_predict_posture(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.embeddings, allow_pickle=False)
    df = pd.DataFrame({"sequence": z["sequence"].astype(str), "frame": z["frame"].astype(int),
                       "split": z["split"].astype(str), "embedding": list(z["embeddings"])})
    model = _tf().keras.models.load_model(args.model)
    rows = []
    for seq, g in df.groupby("sequence", sort=False):
        g = g.sort_values("frame")
        E = np.stack(g["embedding"].to_numpy())
        fr = g["frame"].to_numpy()
        idxs = [i for i in range(len(g) - WINDOW + 1) if np.all(np.diff(fr[i:i + WINDOW]) == 1)]
        if idxs:
            P = model.predict(np.stack([E[i:i + WINDOW] for i in idxs]), batch_size=256, verbose=0)
            for i, p in zip(idxs, P):
                rows.append((seq, int(fr[i + WINDOW - 1]), *p.tolist()))
    pd.DataFrame(rows, columns=["sequence", "frame", "not_lying", "falling", "lying"]).to_csv(
        out / "posture_windows.csv", index=False, float_format="%.5f")
    print(f"[rnn] {len(rows)} fenêtres -> {out / 'posture_windows.csv'}")
    return 0


def cmd_score_routine(args) -> int:
    score_routine(Path(args.model), Path(args.csv), Path(args.out))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train", help="entraîner les deux RNN")
    p.add_argument("--cnn", default="artifacts/cnn")
    p.add_argument("--data", default="data/daily activity recognition")
    p.add_argument("--out", default="artifacts/rnn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("predict-posture", help="inférence fenêtres sur les embeddings CNN")
    p.add_argument("--model", default="artifacts/rnn/posture_lstm.keras")
    p.add_argument("--embeddings", default="artifacts/cnn/embeddings.npz")
    p.add_argument("--out", default="artifacts/rnn")
    p.set_defaults(fn=cmd_predict_posture)
    p = sub.add_parser("score-routine", help="scorer un CSV HAR (deviations)")
    p.add_argument("--model", default="artifacts/rnn/routine_lstm.keras")
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default="artifacts/rnn")
    p.set_defaults(fn=cmd_score_routine)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
