#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
randomforest.py -- décision finale de téléassistance (projet 15).

Le Random Forest reçoit les probabilités temporelles produites par ``rnn.py``
(elles-mêmes issues des silhouettes analysées par ``cnn.py``) et décide :

    No Alert  -> rien à signaler
    Proches   -> prévenir la famille / un proche
    SAMU      -> alerte + immobilité confirmée (personne couchée après la chute)

Caractéristiques (11, identiques au modèle ``rf_final.joblib`` fourni) :
    falling, lying, not_lying, falling_max30, lying_mean10, falling_mean5,
    falling_sum30, lying_delta15, fall_then_lie, falling_speed, lying_mean30

Sous-commandes :
    python randomforest.py train --rnn artifacts/rnn --out artifacts/rf
    python randomforest.py decide --probs artifacts/rnn/rnn_outputs.csv --sequence fall-01
    python randomforest.py importances --model artifacts/rf/rf_model.joblib --out artifacts/rf

Dépendances : numpy, pandas, scikit-learn, joblib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

FEATURES = ["falling", "lying", "not_lying", "falling_max30", "lying_mean10",
            "falling_mean5", "falling_sum30", "lying_delta15", "fall_then_lie",
            "falling_speed", "lying_mean30"]
BASE_COLS = ["falling", "lying", "not_lying"]
SEUIL = 0.6
N_CONSECUTIFS = 10


# --------------------------------------------------------------------------- #
# Features temporelles
# --------------------------------------------------------------------------- #
def build_features(probs) -> pd.DataFrame:
    """probs : tableau [n_frames, 3] ou DataFrame nommé, dans l'ordre falling/lying/not_lying."""
    df = pd.DataFrame(np.asarray(probs, dtype=float), columns=BASE_COLS)
    df["falling_max30"] = df["falling"].rolling(30, min_periods=1).max()
    df["lying_mean10"] = df["lying"].rolling(10, min_periods=1).mean()
    df["falling_mean5"] = df["falling"].rolling(5, min_periods=1).mean()
    df["falling_sum30"] = df["falling"].rolling(30, min_periods=1).sum()
    l5 = df["lying"].rolling(5, min_periods=1).mean()
    df["lying_delta15"] = l5 - l5.shift(15).fillna(0)
    df["fall_then_lie"] = df["falling_max30"] * l5
    df["falling_speed"] = df["falling"].diff().fillna(0).rolling(10, min_periods=1).max()
    df["lying_mean30"] = df["lying"].rolling(30, min_periods=1).mean()
    return df[FEATURES]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les 11 colonnes à un DataFrame trié par (sequence, frame)."""
    out = df.copy().reset_index(drop=True)
    blocks = []
    for _, g in out.groupby("sequence", sort=False):
        f = build_features(g[BASE_COLS].to_numpy())
        f.index = g.index
        blocks.append(f)
    feats = pd.concat(blocks).sort_index()
    out[FEATURES] = feats.to_numpy()
    return out


def alerte_video(proba, seuil: float = SEUIL, n: int = N_CONSECUTIFS) -> bool:
    """Vrai si ``n`` frames consécutives dépassent le seuil."""
    run = 0
    for p in np.asarray(proba, dtype=float):
        run = run + 1 if p > seuil else 0
        if run >= n:
            return True
    return False


def niveau_alerte(proba, lying, seuil: float = SEUIL, n: int = N_CONSECUTIFS,
                  m: int = 30, lying_min: float = 0.5) -> str:
    """No Alert / Proches / SAMU (alerte + immobilité confirmée après l'alerte)."""
    proba = np.asarray(proba, dtype=float)
    lying = np.asarray(lying, dtype=float)
    run = 0
    for i, p in enumerate(proba):
        run = run + 1 if p > seuil else 0
        if run >= n:
            apres = lying[i + 1:i + 1 + m]
            if len(apres) and float(apres.mean()) > lying_min:
                return "SAMU"
            return "Proches"
    return "No Alert"


def load_model(path: Path):
    p = Path(path)
    if not p.exists():
        p = Path(__file__).resolve().parent / "rf_final.joblib"
    if not p.exists():
        return None
    return joblib.load(p)


def decision_config(model_path="artifacts/rf/rf_model.joblib"):
    """Lit le (seuil, N) retenu lors de l'entraînement, avec repli sur les valeurs par défaut."""
    p = Path(model_path).parent / "metrics.json"
    if p.exists():
        try:
            cfg = json.loads(p.read_text()).get("config", {})
            return float(cfg["seuil"]), int(cfg["n_consecutif"])
        except (ValueError, KeyError, TypeError):
            pass
    return SEUIL, N_CONSECUTIFS


def predict_sequence(probs, lying=None, model_path="artifacts/rf/rf_model.joblib",
                     seuil=None, n=None):
    """Décision pour une seule séquence. `probs` : [n,3] falling/lying/not_lying.
    Si `seuil`/`n` ne sont pas fournis, on utilise ceux optimisés à l'entraînement."""
    if seuil is None or n is None:
        cfg_seuil, cfg_n = decision_config(model_path)
        seuil = cfg_seuil if seuil is None else seuil
        n = cfg_n if n is None else n
    probs = np.asarray(probs, float)
    if probs.ndim != 2 or probs.shape[0] == 0:
        return {"niveau": "No Alert", "proba_max": 0.0, "alerte": False}
    X = build_features(probs)
    model = load_model(Path(model_path))
    if model is not None and getattr(model, "n_features_in_", 0) == len(FEATURES):
        p = model.predict_proba(X)[:, 1]
    else:                       # repli sans modèle : probabilité de danger
        p = np.maximum(X["falling"], X["lying"]).to_numpy()
    lying = np.asarray(lying if lying is not None else probs[:, 1], float)
    return {"niveau": niveau_alerte(p, lying, seuil, n),
            "alerte": alerte_video(p, seuil, n),
            "proba_max": float(p.max()),
            "frames_au_dessus_du_seuil": int((p > seuil).sum())}


# --------------------------------------------------------------------------- #
# Entraînement / évaluation
# --------------------------------------------------------------------------- #
def cmd_train(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = add_features(pd.read_csv(Path(args.rnn) / "rnn_outputs.csv"))
    df = df.sort_values(["sequence", "frame"]).reset_index(drop=True)
    df["target"] = (df["sequence"].str.startswith("fall")
                    & (df["true_class"] != "not_lying")).astype(int)
    dev = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"[rf] dev={len(dev)} images / {dev.sequence.nunique()} séquences, "
          f"test={len(test)} images / {test.sequence.nunique()} séquences "
          f"(target dev={dev.target.mean():.3f})")

    def make():
        return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                      min_samples_leaf=10, max_depth=6,
                                      random_state=args.seed, n_jobs=-1)

    # Optimisation du couple (seuil, nombre de frames consécutives) en GroupKFold.
    grid = [(s, k) for s in [0.5, 0.6, 0.7, 0.8, 0.9] for k in [5, 10, 15]]
    totals = {g: [0, 0, 0] for g in grid}      # TP, FN, FP (niveau vidéo)
    for tr_i, va_i in GroupKFold(n_splits=5).split(dev, dev["target"], groups=dev["sequence"]):
        m = make().fit(dev.loc[tr_i, FEATURES], dev.loc[tr_i, "target"])
        fold = dev.loc[va_i].copy()
        fold["proba"] = m.predict_proba(fold[FEATURES])[:, 1]
        for seq, g in fold.groupby("sequence"):
            vrai = seq.startswith("fall")
            p = g["proba"].to_numpy()
            for cfg in grid:
                a = alerte_video(p, *cfg)
                totals[cfg][0] += bool(vrai and a)
                totals[cfg][1] += bool(vrai and not a)
                totals[cfg][2] += bool((not vrai) and a)
    rows = []
    for (s, k), (tp, fn, fp) in totals.items():
        prec = tp / (tp + fp) if tp + fp else 0.0
        rapp = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rapp / (prec + rapp) if prec + rapp else 0.0
        rows.append({"seuil": s, "n_consecutif": k, "TP": tp, "FN": fn, "FP": fp,
                     "precision": prec, "recall": rapp, "f1": f1})
    cv = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    cv.to_csv(out / "seuil_cv.csv", index=False)
    best = cv.iloc[0]
    seuil, ncons = float(best["seuil"]), int(best["n_consecutif"])
    print(f"[rf] meilleur couple CV : seuil={seuil}, N={ncons} (F1={best['f1']:.3f})")

    model = make().fit(dev[FEATURES], dev["target"])
    joblib.dump(model, out / "rf_model.joblib")

    # Évaluation finale sur les séquences de test jamais vues.
    test["proba"] = model.predict_proba(test[FEATURES])[:, 1]
    dec = []
    for seq, g in test.groupby("sequence"):
        p = g["proba"].to_numpy()
        lvl = niveau_alerte(p, g["lying"].to_numpy(), seuil, ncons)
        dec.append({"sequence": seq, "split": "test", "vraie_chute": seq.startswith("fall"),
                    "niveau": lvl, "alerte": lvl != "No Alert", "proba_max": float(p.max()),
                    "n_frames": len(g)})
    dec_df = pd.DataFrame(dec).sort_values("sequence")
    dec_df.to_csv(out / "rf_sequence_decisions.csv", index=False)
    print("\n=== RF — décisions sur le test ===")
    print(pd.crosstab(dec_df["vraie_chute"], dec_df["niveau"]).to_string())

    cms = confusion_matrix(dec_df["vraie_chute"], dec_df["alerte"], labels=[False, True]).tolist()
    rep = {"config": {"features": FEATURES, "seuil": seuil, "n_consecutif": ncons,
                      "n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10},
           "cv": json.loads(cv.to_json(orient="records")),
           "test_confusion_matrix": cms,
           "test_sequence_decisions": json.loads(dec_df.to_json(orient="records")),
           "feature_importances": dict(zip(FEATURES, map(float, model.feature_importances_)))}
    (out / "metrics.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[rf] terminé. Modèle et métriques dans {out.resolve()}")
    return 0


def cmd_decide(args) -> int:
    df = pd.read_csv(args.probs)
    if args.sequence:
        df = df[df["sequence"] == args.sequence]
    if df.empty:
        print(json.dumps({"niveau": "No Alert", "raison": "aucune frame"}))
        return 0
    df = df.sort_values("frame")
    res = predict_sequence(df[BASE_COLS].to_numpy(), df["lying"].to_numpy(),
                           args.model, args.seuil, args.n)
    res["sequence"] = args.sequence or "sequence"
    res["n_frames"] = len(df)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_importances(args) -> int:
    model = load_model(Path(args.model))
    if model is None:
        sys.exit("[rf] modèle introuvable")
    imp = pd.Series(model.feature_importances_, index=getattr(model, "feature_names_in_", FEATURES))
    imp = imp.sort_values(ascending=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    imp.to_csv(out / "rf_feature_importances.csv", header=["importance"])
    print(imp.to_string())
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train", help="entraîner le RF et choisir le seuil d'alerte")
    p.add_argument("--rnn", default="artifacts/rnn"); p.add_argument("--out", default="artifacts/rf")
    p.add_argument("--seed", type=int, default=42); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("decide", help="décision pour une séquence")
    p.add_argument("--probs", default="artifacts/rnn/rnn_outputs.csv")
    p.add_argument("--sequence", default=None)
    p.add_argument("--model", default="artifacts/rf/rf_model.joblib")
    p.add_argument("--seuil", type=float, default=None, help="défaut : valeur optimisée à l'entraînement")
    p.add_argument("--n", type=int, default=None, help="défaut : valeur optimisée à l'entraînement")
    p.set_defaults(fn=cmd_decide)
    p = sub.add_parser("importances", help="importance des features")
    p.add_argument("--model", default="artifacts/rf/rf_model.joblib")
    p.add_argument("--out", default="artifacts/rf"); p.set_defaults(fn=cmd_importances)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
