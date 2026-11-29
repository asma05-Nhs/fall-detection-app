#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline.py -- lien entre cnn.py, rnn.py, randomforest.py et l'interface Streamlit.

Deux rôles :

1. ``python pipeline.py run-all`` : entraîne successivement les trois modèles.
2. Classe ``Pipeline`` utilisée par ``app.py`` : charge les artifacts une seule
   fois et fournit les décisions / séries temporelles à afficher, y compris pour
   une séquence-depth inédite ( ZIP ou dossier de PNG ).

Chaîne : silhouettes de profondeur -> CNN (posture par image + embedding)
                         -> RNN (posture temporelle + routine quotidienne)
                         -> Random Forest (No Alert / Proches / SAMU).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data"
CNN_DIR = ROOT / "artifacts" / "cnn"
RNN_DIR = ROOT / "artifacts" / "rnn"
RF_DIR = ROOT / "artifacts" / "rf"


# --------------------------------------------------------------------------- #
# Entraînement complet
# --------------------------------------------------------------------------- #
def run_all(data_dir=DEFAULT_DATA, cnn_out=CNN_DIR, rnn_out=RNN_DIR,
            rf_out=RF_DIR, epochs=15, cnn_epochs=None, rnn_epochs=None) -> None:
    data_dir, cnn_out, rnn_out, rf_out = map(Path, (data_dir, cnn_out, rnn_out, rf_out))
    ur_dir = data_dir / "ur fall detection"
    har_dir = data_dir / "daily activity recognition"
    steps = [
        [sys.executable, str(ROOT / "cnn.py"), "train", "--data", str(ur_dir),
         "--out", str(cnn_out), "--epochs", str(cnn_epochs or epochs)],
        [sys.executable, str(ROOT / "rnn.py"), "train", "--cnn", str(cnn_out),
         "--data", str(har_dir), "--out", str(rnn_out), "--epochs", str(rnn_epochs or epochs)],
        [sys.executable, str(ROOT / "randomforest.py"), "train",
         "--rnn", str(rnn_out), "--out", str(rf_out)],
    ]
    for cmd in steps:
        print("\n" + "=" * 78 + f"\n$ {' '.join(cmd)}\n" + "=" * 78, flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)


# --------------------------------------------------------------------------- #
# API utilisée par Streamlit
# --------------------------------------------------------------------------- #
class Pipeline:
    def __init__(self, cnn_dir=CNN_DIR, rnn_dir=RNN_DIR, rf_dir=RF_DIR):
        self.cnn_dir, self.rnn_dir, self.rf_dir = map(Path, (cnn_dir, rnn_dir, rf_dir))
        self._models = {}

    # ------------------------------------------------------------------ #
    def ready(self) -> dict[str, bool]:
        return {
            "CNN": (self.cnn_dir / "model.keras").exists(),
            "RNN": (self.rnn_dir / "posture_lstm.keras").exists()
                   and (self.rnn_dir / "routine_lstm.keras").exists(),
            "Random Forest": (self.rf_dir / "rf_model.joblib").exists()
                             or (ROOT / "rf_final.joblib").exists(),
        }

    @staticmethod
    def _read_json(path: Path):
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (ValueError, OSError):
                return {}
        return {}

    def metrics(self) -> dict:
        return {"cnn": self._read_json(self.cnn_dir / "metrics.json"),
                "rnn": self._read_json(self.rnn_dir / "metrics.json"),
                "rf": self._read_json(self.rf_dir / "metrics.json"),
                "cnn_config": self._read_json(self.cnn_dir / "preprocessing.json")}

    def datasets(self) -> dict:
        ur = DEFAULT_DATA / "ur fall detection"
        har = DEFAULT_DATA / "daily activity recognition"
        out = {
            "UR Fall — archives depth": len(list(ur.glob("*-cam0-d.zip"))),
            "UR Fall — labels": 0, "HAR train (lignes)": 0, "HAR test (lignes)": 0,
        }
        for p in ur.glob("urfall-cam0-*.csv"):
            with p.open() as fh:
                out["UR Fall — labels"] += sum(1 for _ in fh)
        for name, key in (("train.csv", "HAR train (lignes)"), ("test.csv", "HAR test (lignes)")):
            p = har / name
            if p.exists():
                with p.open() as fh:
                    out[key] = sum(1 for _ in fh) - 1
        return out

    def _model(self, name: str, path: Path):
        if name not in self._models:
            import tensorflow as tf
            self._models[name] = tf.keras.models.load_model(path)
        return self._models[name]

    # ------------------------------------------------------------------ #
    def sequences(self, split=None) -> list[str]:
        p = self.rnn_dir / "rnn_outputs.csv"
        if not p.exists():
            return []
        df = pd.read_csv(p, usecols=["sequence", "split"])
        if split:
            df = df[df["split"] == split]
        return sorted(df["sequence"].unique().tolist())

    def stored_sequence(self, seq: str) -> dict | None:
        p = self.rnn_dir / "rnn_outputs.csv"
        if not p.exists():
            return None
        df = pd.read_csv(p)
        g = df[df["sequence"] == seq].sort_values("frame")
        if g.empty:
            return None
        from randomforest import predict_sequence
        result = predict_sequence(g[["falling", "lying", "not_lying"]].to_numpy(),
                                  g["lying"].to_numpy(), self.rf_dir / "rf_model.joblib")
        return {"frames": g["frame"].to_numpy(),
                "cnn": g[["cnn_not_lying", "cnn_falling", "cnn_lying"]].to_numpy(),
                "rnn": g[["not_lying", "falling", "lying"]].to_numpy(),
                "true_class": g["true_class"].tolist(), "decision": result, "split": g["split"].iloc[0]}

    def routine(self, limit: int = 400) -> pd.DataFrame | None:
        p = self.rnn_dir / "routine_scores.csv"
        return pd.read_csv(p).head(limit) if p.exists() else None

    def rf_decisions(self) -> pd.DataFrame | None:
        p = self.rf_dir / "rf_sequence_decisions.csv"
        return pd.read_csv(p) if p.exists() else None

    def feature_importances(self) -> pd.Series | None:
        p = self.rf_dir / "rf_feature_importances.csv"
        if p.exists():
            return pd.read_csv(p, index_col=0).iloc[:, 0]
        m = self.metrics()["rf"].get("feature_importances")
        if m:
            return pd.Series(m).sort_values(ascending=False)
        return None

    # ------------------------------------------------------------------ #
    def analyze_depth(self, source: str | Path, seq: str | None = None,
                      sample: int = 24) -> dict:
        """Analyse un ZIP *-cam0-d.zip ou un dossier de PNG depth inédit."""
        import cnn
        import randomforest as rf
        src = Path(source)
        kind = (seq or src.stem).split("-")[0].lower()
        if kind not in ("fall", "adl"):
            kind = "fall"
        if src.is_dir():
            pairs = list(cnn.read_depth_dir(src, kind))
        else:
            pairs = list(cnn.read_depth_zip(src, kind))
        if not pairs:
            raise ValueError("Aucune image de profondeur trouvée dans la source.")
        mm = [d for _, d in pairs]
        cfg = self.metrics().get("cnn_config", {})
        size = int(cfg.get("size", 64))
        thr = float(cfg.get("depth_thr", 120.0))
        area = int(cfg.get("min_area", 150))
        X, found = cnn.process_sequence(mm, size=size, thr_mm=thr, min_area=area)

        model = self._model("cnn", self.cnn_dir / "model.keras")
        P, E = cnn.run_model(model, X)
        R = P.copy()
        rp = self.rnn_dir / "posture_lstm.keras"
        frames = np.array([f for f, _ in pairs], dtype=int)
        if rp.exists():
            rnn_model = self._model("posture", rp)
            idxs = [i for i in range(len(frames) - 9) if np.all(np.diff(frames[i:i + 10]) == 1)]
            if idxs:
                pred = rnn_model.predict(np.stack([E[i:i + 10] for i in idxs]),
                                         batch_size=256, verbose=0)
                for i, p in zip(idxs, pred):
                    R[i + 9] = p
        decision = rf.predict_sequence(R[:, [1, 2, 0]], R[:, 2],
                                       self.rf_dir / "rf_model.joblib")
        step = max(1, len(X) // sample)
        return {
            "sequence": seq or src.stem,
            "frames": frames,
            "found": found,
            "silhouettes": X[::step],
            "cnn": P, "rnn": R,
            "decision": decision,
            "n_frames": len(X),
            "n_silhouettes": int(found.sum()),
        }


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", choices=["run-all"], default="run-all",
                    help="action à exécuter (défaut : run-all)")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--cnn-epochs", type=int, default=None)
    ap.add_argument("--rnn-epochs", type=int, default=None)
    ap.add_argument("--only", choices=["all", "cnn", "rnn", "rf"], default="all")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.only == "all":
        run_all(args.data, epochs=args.epochs, cnn_epochs=args.cnn_epochs, rnn_epochs=args.rnn_epochs)
        return 0
    import cnn, rnn, randomforest as rf
    ur = Path(args.data) / "ur fall detection"
    har = Path(args.data) / "daily activity recognition"
    if args.only == "cnn":
        a = argparse.Namespace(data=str(ur), out=str(CNN_DIR), size=64, depth_thr=120.0,
                               min_area=150, max_frames=0, seed=42, force=False,
                               epochs=args.cnn_epochs or args.epochs, batch=64, patience=6, max_seqs=0)
        return cnn.cmd_train(a)
    if args.only == "rnn":
        a = argparse.Namespace(cnn=str(CNN_DIR), data=str(har), out=str(RNN_DIR),
                               epochs=args.rnn_epochs or args.epochs, batch=128)
        return rnn.cmd_train(a)
    a = argparse.Namespace(rnn=str(RNN_DIR), out=str(RF_DIR), seed=42)
    return rf.cmd_train(a)


if __name__ == "__main__":
    raise SystemExit(main())
