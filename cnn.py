#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cnn.py -- CNN de classification de postures pour le projet 15 (UR Fall Detection).

Rôle dans la chaîne
-------------------
1. Lit les cartes de profondeur Kinect (caméra 0) directement dans les archives
   ``fall-XX-cam0-d.zip`` / ``adl-XX-cam0-d.zip`` du dossier ``data/ur fall detection``.
2. Convertit chaque image en **silhouette 64x64** (fond de profondeur par percentile,
   seuil, morphologie, recadrage sur la personne). Aucune image RGB n'est lue ni
   affichée : la vie privée est préservée.
3. Entraîne un petit CNN (16-32-64-128 filtres) qui classe chaque image en :
       not_lying (label -1), falling (label 0), lying (label 1).
4. Évalue sur des **séquences entières jamais vues** (split par séquence, pas par image).
5. Exporte les probabilités image par image et un embedding 64-D utilisés par
   ``rnn.py`` puis ``randomforest.py``.

Sous-commandes
--------------
    python cnn.py inspect  --data "data/ur fall detection"
    python cnn.py preview  --data "data/ur fall detection" --out artifacts/cnn
    python cnn.py train    --data "data/ur fall detection" --out artifacts/cnn --epochs 20
    python cnn.py predict  --model artifacts/cnn/model.keras --zip ".../fall-01-cam0-d.zip"

Dépendances : numpy, pandas, Pillow, scipy, scikit-learn, tensorflow (+ keras).
matplotlib est optionnel (uniquement pour les graphiques PNG).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, label as ndi_label

CLASS_NAMES = ["not_lying", "falling", "lying"]          # ordre de sortie du CNN
DATASET_TO_CLASS = {-1: 0, 0: 1, 1: 2}
IMG_SIZE = 64
PROC_WIDTH = 320
EMB_DIM = 64
DEPTH_C = {"fall": 6000.0, "adl": 7000.0}               # constante UR cam0
SEQ_RE = re.compile(r"(fall|adl)[-_ ]?(\d+)", re.IGNORECASE)
OPEN_K = np.ones((3, 3), dtype=bool)
CLOSE_K = np.ones((9, 9), dtype=bool)


# --------------------------------------------------------------------------- #
# Découverte du dataset
# --------------------------------------------------------------------------- #
def seq_name(text: str) -> str | None:
    m = SEQ_RE.search(str(text))
    return f"{m.group(1).lower()}-{int(m.group(2)):02d}" if m else None


def frame_number(name: str) -> int:
    nums = re.findall(r"\d+", Path(name).stem)
    return int(nums[-1]) if nums else -1


def find_depth_zips(data_dir: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(Path(data_dir).rglob("*.zip")):
        n = p.name.lower()
        if "cam1" in n or "-cam0-d" not in n:
            continue
        s = seq_name(p.name)
        if s:
            out[s] = p
    return out


def find_label_csvs(data_dir: Path) -> list[Path]:
    return sorted(p for p in Path(data_dir).rglob("*.csv")
                  if "urfall" in p.name.lower() and "cam1" not in p.name.lower())


def load_labels(paths: list[Path]) -> pd.DataFrame:
    """Retourne seq/frame/label (−1=debout, 0=chute, 1=couché)."""
    parts = []
    for p in paths:
        d = pd.read_csv(p, header=None, dtype=str, sep=r"[;,]" , engine="python")
        if d.shape[1] < 3:
            d = pd.read_csv(p, header=None, dtype=str)
        if d.shape[1] < 3:
            raise ValueError(f"{p}: 3 colonnes attendues (sequence, frame, label)")
        d = pd.DataFrame({
            "seq": [seq_name(x) for x in d.iloc[:, 0]],
            "frame": pd.to_numeric(d.iloc[:, 1], errors="coerce"),
            "label": pd.to_numeric(d.iloc[:, 2], errors="coerce"),
        }).dropna()
        d = d[d["label"].isin([-1, 0, 1])]
        d["frame"] = d["frame"].astype(int)
        d["label"] = d["label"].astype(int)
        parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["seq", "frame", "label"])
    return pd.concat(parts, ignore_index=True)


def read_depth_zip(zip_path: Path, seq_kind: str, max_frames: int = 0):
    """Génère (frame, mm_float32) pour chaque PNG16 d'une archive, sans extraction disque."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".png")]
        names.sort(key=frame_number)
        if max_frames:
            names = names[:max_frames]
        c = DEPTH_C.get(seq_kind, 6000.0)
        for name in names:
            with Image.open(io.BytesIO(zf.read(name))) as im:
                raw = np.asarray(im, dtype=np.uint16)
            if raw.ndim == 3:
                raw = raw[..., 0]
            h, w = raw.shape
            if w > PROC_WIDTH:
                step = max(1, int(round(w / PROC_WIDTH)))
                raw = raw[::step, ::step]
            yield frame_number(name), raw.astype(np.float32) * (c / 65535.0)


def read_depth_dir(folder: Path, seq_kind: str, max_frames: int = 0):
    files = sorted((p for p in Path(folder).glob("*.png")), key=lambda p: frame_number(p.name))
    if max_frames:
        files = files[:max_frames]
    c = DEPTH_C.get(seq_kind, 6000.0)
    for p in files:
        with Image.open(p) as im:
            raw = np.asarray(im, dtype=np.uint16)
        if raw.ndim == 3:
            raw = raw[..., 0]
        h, w = raw.shape
        if w > PROC_WIDTH:
            step = max(1, int(round(w / PROC_WIDTH)))
            raw = raw[::step, ::step]
        yield frame_number(p.name), raw.astype(np.float32) * (c / 65535.0)


# --------------------------------------------------------------------------- #
# Silhouettes (privacy preserving)
# --------------------------------------------------------------------------- #
def depth_background(depths: list[np.ndarray], n_samples: int = 30, percentile: float = 80.0) -> np.ndarray:
    ids = np.linspace(0, len(depths) - 1, min(len(depths), n_samples)).astype(int)
    st = np.stack([depths[i] for i in ids]).astype(np.float32)
    valid = st > 0
    st = np.where(valid, st, np.inf)
    st.sort(axis=0)
    cnt = valid.sum(axis=0)
    k = np.clip(np.floor(percentile / 100.0 * (cnt - 1)).astype(np.int64), 0, None)
    bg = np.take_along_axis(st, k[None], axis=0)[0]
    bg[cnt == 0] = 0.0
    return bg.astype(np.float32)


def largest_blob(mask: np.ndarray, min_area: int = 150) -> np.ndarray | None:
    lab, n = ndi_label(mask)
    if n == 0:
        return None
    areas = np.bincount(lab.ravel())[1:]
    imax = int(areas.argmax())
    if areas[imax] < min_area:
        return None
    keep = [i + 1 for i, a in enumerate(areas) if a >= max(min_area, 0.25 * areas[imax])]
    return np.isin(lab, keep)


def depth_silhouette(mm: np.ndarray, bg: np.ndarray, thr_mm: float, min_area: int) -> np.ndarray | None:
    valid = (mm > 0) & (bg > 0)
    m = valid & ((bg - mm) > thr_mm)
    if not m.any():
        return None
    m = binary_opening(m, structure=OPEN_K)
    m = binary_closing(m, structure=CLOSE_K)
    return largest_blob(m, min_area)


def to_square(mask: np.ndarray, size: int = IMG_SIZE, margin: float = 0.08) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((size, size), np.uint8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    side = max(int(round(max(h, w) * (1 + 2 * margin))), 2)
    canvas = np.zeros((side, side), np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    # `crop` est un masque booléen : il faut écrire 255 (et non 1) pour une image 8 bits visible.
    canvas[oy:oy + h, ox:ox + w] = crop.astype(np.uint8) * 255
    im = Image.fromarray(canvas, mode="L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(im, dtype=np.uint8)


def process_sequence(depths: list[np.ndarray], size: int = IMG_SIZE,
                     thr_mm: float = 120.0, min_area: int = 150):
    """Une séquence -> X uint8 [n,size,size] et found bool [n]."""
    n = len(depths)
    X = np.zeros((n, size, size), np.uint8)
    found = np.zeros(n, dtype=bool)
    if n == 0:
        return X, found
    bg = depth_background(depths)
    for i, mm in enumerate(depths):
        m = depth_silhouette(mm, bg, thr_mm, min_area)
        if m is not None:
            X[i] = to_square(m, size)
            found[i] = True
    return X, found


def depth_preview(mm: np.ndarray) -> np.ndarray:
    """Visualisation sans RGB : profondeur convertie en niveaux de gris (proche = clair)."""
    v = np.clip(mm / 6000.0, 0, 1)
    out = (255 * (1 - v)).astype(np.uint8)
    out[mm <= 0] = 0
    return out


# --------------------------------------------------------------------------- #
# Cache et splits
# --------------------------------------------------------------------------- #
def build_cache(args) -> dict:
    data_dir, out_dir = Path(args.data), Path(args.out)
    tag = f"silhouettes_s{args.size}_t{args.depth_thr:g}_a{args.min_area}"
    cache = out_dir / "cache" / f"{tag}.npz"
    if cache.exists() and not args.force:
        print(f"[cnn] cache réutilisé : {cache}")
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}

    zips = find_depth_zips(data_dir)
    labels = load_labels(find_label_csvs(data_dir))
    lab_by_seq = {s: dict(zip(g["frame"], g["label"])) for s, g in labels.groupby("seq")}
    print(f"[cnn] archives depth trouvées : {len(zips)}, lignes de labels : {len(labels)}")
    if not zips or labels.empty:
        sys.exit("[cnn] dataset introuvable : vérifiez --data et les fichiers urfall-cam0-*.csv")

    Xs, ys, seqs, frames, raw_labels, founds = [], [], [], [], [], []
    t0 = time.time()
    common = sorted(set(zips) & set(lab_by_seq))
    if args.max_seqs:
        common = [s for s in common if s.startswith("fall")][:args.max_seqs] + \
                 [s for s in common if s.startswith("adl")][:args.max_seqs]
    for i, seq in enumerate(common, 1):
        pairs = [(f, mm) for f, mm in read_depth_zip(zips[seq], seq.split("-")[0])]
        # Les archives et les CSV utilisent la même numérotation (001 -> frame 1).
        keep = [(f, mm) for f, mm in pairs if f in lab_by_seq[seq]]
        if not keep:
            print(f"[cnn] {seq}: aucune frame correspondant aux labels (ignorée)")
            continue
        fr = [f for f, _ in keep]
        X, found = process_sequence([mm for _, mm in keep], args.size, args.depth_thr, args.min_area)
        Xs.append(X[found])
        founds.append(found[found])
        ys += [DATASET_TO_CLASS[int(lab_by_seq[seq][f])] for f, ok in zip(fr, found) if ok]
        raw_labels += [int(lab_by_seq[seq][f]) for f, ok in zip(fr, found) if ok]
        frames += [f for f, ok in zip(fr, found) if ok]
        seqs += [seq] * int(found.sum())
        print(f"[cnn] {i:2d}/{len(common)} {seq}: {len(found)} images, "
              f"silhouette trouvée {int(found.sum())} ({time.time()-t0:.0f}s)", flush=True)

    if not Xs:
        sys.exit("[cnn] aucune image exploitable")
    data = {
        "X": np.concatenate(Xs),
        "y": np.asarray(ys, np.int64),
        "seq": np.asarray(seqs),
        "frame": np.asarray(frames, np.int64),
        "label": np.asarray(raw_labels, np.int64),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    print(f"[cnn] cache sauvegardé : {cache} ({len(ys)} images)")
    return data


def split_sequences(seqs, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for kind in ("fall", "adl"):
        s = sorted(x for x in seqs if x.startswith(kind))
        rng.shuffle(s)
        n = len(s)
        nt = max(1, int(round(n * test_frac))) if n >= 3 else 0
        nv = max(1, int(round(n * val_frac))) if n >= 4 else 0
        for i, name in enumerate(s):
            out[name] = "test" if i < nt else "val" if i < nt + nv else "train"
    return out


# --------------------------------------------------------------------------- #
# Modèle Keras
# --------------------------------------------------------------------------- #
def make_model(n_classes: int = 3, emb_dim: int = EMB_DIM, size: int = IMG_SIZE):
    tf = _tf()
    inp = tf.keras.Input(shape=(size, size, 1), name="silhouette")
    x = tf.keras.layers.RandomFlip("horizontal")(inp)
    x = tf.keras.layers.RandomTranslation(0.08, 0.08)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    for f in (16, 32, 64, 128):
        x = tf.keras.layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    emb = tf.keras.layers.Dense(emb_dim, activation="relu", name="embedding")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax", name="posture")(emb)
    model = tf.keras.Model(inp, out, name="urfall_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def _tf():
    try:
        import tensorflow as tf
    except ImportError as e:
        sys.exit("TensorFlow est requis pour cette commande (pip install tensorflow keras).")
    return tf


def embed_model(model):
    tf = _tf()
    return tf.keras.Model(model.input, model.get_layer("embedding").output)


def run_model(model, X: np.ndarray, batch: int = 256):
    """X uint8 [n,S,S] -> (probs [n,3], embeddings [n,64])."""
    if len(X) == 0:
        return np.zeros((0, len(CLASS_NAMES)), np.float32), np.zeros((0, EMB_DIM), np.float32)
    emb = embed_model(model)
    x = X.astype(np.float32)[..., None] / 255.0
    return model.predict(x, batch_size=batch, verbose=0), emb.predict(x, batch_size=batch, verbose=0)


# --------------------------------------------------------------------------- #
# Graphiques (matplotlib optionnel)
# --------------------------------------------------------------------------- #
def save_confusion_matrix(out: Path, cm: np.ndarray):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        (out / "confusion_matrix.txt").write_text(str(cm))
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("prédit"), ax.set_ylabel("réel")
    ax.set_title("CNN — matrice de confusion (test)")
    top = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > top / 2 else "black")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=140)
    plt.close(fig)


def save_training_curves(out: Path, history: list[dict]):
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        (out / "training_curves.txt").write_text(json.dumps(history, indent=2))
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_xlabel("époque"), ax[0].set_ylabel("loss"), ax[0].legend()
    ax[1].plot(ep, [h["val_acc"] for h in history], label="accuracy")
    ax[1].plot(ep, [h["val_f1"] for h in history], label="macro-F1")
    ax[1].set_xlabel("époque"), ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Commandes
# --------------------------------------------------------------------------- #
def cmd_inspect(args) -> int:
    data = Path(args.data)
    zips, csvs = find_depth_zips(data), find_label_csvs(data)
    lab = load_labels(csvs)
    overlap = sum(1 for s in zips if s in set(lab["seq"]))
    print(f"Dossier          : {data}")
    print(f"Archives depth   : {len(zips)} (fall: {sum(s.startswith('fall') for s in zips)}, "
          f"adl: {sum(s.startswith('adl') for s in zips)})")
    print(f"Fichiers labels  : {[p.name for p in csvs]}")
    print(f"Lignes de labels : {len(lab)} ; distribution : {lab['label'].value_counts().to_dict()}")
    print(f"Séquences communes archives/labels : {overlap}")
    if overlap < 2:
        print("PROBLÈME : il faut les archives *-cam0-d.zip et les deux urfall-cam0-*.csv")
        return 1
    print("OK — dataset utilisable. Lancez: python cnn.py preview --data ... --out ...")
    return 0


def cmd_preview(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zips = find_depth_zips(Path(args.data))
    seqs = args.seq or [next((s for s in zips if s.startswith("fall")), None),
                        next((s for s in zips if s.startswith("adl")), None)]
    tiles = []
    for seq in filter(None, seqs):
        pairs = list(read_depth_zip(zips[seq], seq.split("-")[0]))
        if args.max_frames:
            pairs = pairs[:args.max_frames]
        mm = [d for _, d in pairs]
        X, found = process_sequence(mm, args.size, args.depth_thr, args.min_area)
        picks = np.linspace(0, len(mm) - 1, min(8, len(mm))).astype(int)
        row = []
        for i in picks:
            top = np.asarray(Image.fromarray(depth_preview(mm[i])).resize((128, 96)))
            bot = np.asarray(Image.fromarray(X[i]).resize((128, 128), Image.Resampling.NEAREST))
            row.append(np.vstack([top, bot]))
        tiles.append(np.hstack(row))
        print(f"{seq}: silhouette trouvée dans {found.sum()}/{len(found)} frames")
    if not tiles:
        return 1
    Image.fromarray(np.vstack(tiles)).save(out / "preview.png")
    print(f"Preview sauvegardée : {out / 'preview.png'} (haut=profondeur, bas=silhouette)")
    return 0


def cmd_train(args) -> int:
    tf = _tf()
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = build_cache(args)
    X, y, seqs = data["X"], data["y"], data["seq"]
    split_map = split_sequences(sorted(set(seqs.tolist())), args.seed)
    sp = np.array([split_map[s] for s in seqs.tolist()])
    idx = {k: np.where(sp == k)[0] for k in ("train", "val", "test")}
    for k in idx:
        ss = sorted({s for s, v in split_map.items() if v == k})
        print(f"[cnn] {k:5s}: {len(ss):2d} séquences, {len(idx[k]):5d} images, "
              f"classes {np.bincount(y[idx[k]], minlength=3).tolist()}")
    if len(idx["train"]) == 0 or len(idx["val"]) == 0:
        sys.exit("[cnn] pas assez de séquences pour train/val")

    counts = np.bincount(y[idx["train"]], minlength=3).astype(float)
    weights = np.minimum(counts.sum() / (3 * np.maximum(counts, 1)), 10.0)
    print(f"[cnn] poids des classes : {np.round(weights, 2).tolist()}")

    model = make_model(size=args.size)
    xtr = X[idx["train"]].astype(np.float32)[..., None] / 255.0
    ytr = y[idx["train"]]
    xval = X[idx["val"]].astype(np.float32)[..., None] / 255.0
    yval = y[idx["val"]]

    best_f1, best_ep, bad, best_w = -1.0, 0, 0, None
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        h = model.fit(xtr, ytr, sample_weight=weights[ytr], batch_size=args.batch,
                      epochs=1, verbose=0)
        P, _ = run_model(model, X[idx["val"]], args.batch)
        pv = P.argmax(1)
        acc = float((pv == yval).mean())
        f1 = float(f1_score(yval, pv, average="macro", labels=[0, 1, 2], zero_division=0))
        vloss = float(-np.log(np.clip(P[np.arange(len(yval)), yval], 1e-8, 1)).mean())
        rec = {"epoch": ep, "train_loss": float(h.history["loss"][0]), "val_loss": vloss,
               "val_acc": acc, "val_f1": f1}
        history.append(rec)
        star = ""
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            best_w = [w.copy() for w in model.get_weights()]
            star = " *best*"
        else:
            bad += 1
        print(f"[cnn] ep {ep:3d}/{args.epochs} loss {rec['train_loss']:.4f} val_loss {vloss:.4f} "
              f"val_acc {acc:.3f} val_F1 {f1:.3f} ({time.time()-t0:.0f}s){star}", flush=True)
        if bad >= args.patience:
            print(f"[cnn] early stopping à l'époque {ep}")
            break
    if best_w is not None:
        model.set_weights(best_w)

    model.save(out / "model.keras")
    cfg = {"mode": "depth_silhouette", "size": args.size, "depth_thr": args.depth_thr,
           "min_area": args.min_area, "seed": args.seed, "epochs_run": len(history),
           "best_epoch": best_ep, "best_val_f1": best_f1, "classes": CLASS_NAMES,
           "split": split_map, "n_images": int(len(y))}
    (out / "preprocessing.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    save_training_curves(out, history)

    Pt, Et = run_model(model, X[idx["test"]], args.batch) if len(idx["test"]) else (None, None)
    report = {"config": cfg, "history": history}
    if Pt is not None and len(idx["test"]):
        ytest = y[idx["test"]]
        cm = confusion_matrix(ytest, Pt.argmax(1), labels=[0, 1, 2])
        txt = classification_report(ytest, Pt.argmax(1), labels=[0, 1, 2],
                                    target_names=CLASS_NAMES, zero_division=0)
        (out / "test_report.txt").write_text(
            txt + "\nMatrice de confusion (lignes=réel, colonnes=prédit) :\n" + str(cm) + "\n")
        report["test_report"] = classification_report(ytest, Pt.argmax(1), labels=[0, 1, 2],
                                                      target_names=CLASS_NAMES, zero_division=0,
                                                      output_dict=True)
        report["confusion_matrix"] = cm.tolist()
        save_confusion_matrix(out, cm)
        print("\n=== TEST (séquences jamais vues) ===\n" + txt)

    P, E = run_model(model, X, args.batch)
    pd.DataFrame({
        "sequence": seqs, "frame": data["frame"],
        "kind": [s.split("-")[0] for s in seqs.tolist()],
        "split": sp, "true_label": data["label"],
        "true_class": [CLASS_NAMES[c] for c in y],
        "pred_class": [CLASS_NAMES[c] for c in P.argmax(1)],
        "p_not_lying": P[:, 0], "p_falling": P[:, 1], "p_lying": P[:, 2],
    }).to_csv(out / "frame_predictions.csv", index=False, float_format="%.5f")
    np.savez_compressed(out / "embeddings.npz", embeddings=E.astype(np.float32),
                        sequence=seqs, frame=data["frame"], split=sp, label=y)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[cnn] terminé. Résultats dans {out.resolve()}")
    return 0


def cmd_predict(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tf = _tf()
    model = tf.keras.models.load_model(args.model)
    zips = find_depth_zips(Path(args.data)) if args.data else {}
    if args.zip:
        seq = seq_name(Path(args.zip).name) or "sequence"
        pairs = list(read_depth_zip(Path(args.zip), seq.split("-")[0], args.max_frames))
    elif args.dir:
        seq = seq_name(str(args.dir)) or "sequence"
        pairs = list(read_depth_dir(Path(args.dir), seq.split("-")[0], args.max_frames))
    elif seq := seq_name(args.seq or ""):
        if seq not in zips:
            sys.exit(f"[cnn] séquence {seq} introuvable dans {args.data}")
        pairs = list(read_depth_zip(zips[seq], seq.split("-")[0], args.max_frames))
    else:
        sys.exit("[cnn] indiquez --zip, --dir ou --seq avec --data")
    mm = [d for _, d in pairs]
    X, found = process_sequence(mm, args.size, args.depth_thr, args.min_area)
    P, E = run_model(model, X)
    df = pd.DataFrame({"frame": [f for f, _ in pairs], "silhouette_found": found,
                       "pred_class": [CLASS_NAMES[c] for c in P.argmax(1)],
                       "p_not_lying": P[:, 0], "p_falling": P[:, 1], "p_lying": P[:, 2]})
    df.to_csv(out / "cnn_sequence_predictions.csv", index=False, float_format="%.5f")
    picks = np.linspace(0, len(mm) - 1, min(12, len(mm))).astype(int)
    tiles = [np.asarray(Image.fromarray(X[i]).resize((80, 80), Image.Resampling.NEAREST))
             for i in picks]
    Image.fromarray(np.hstack(tiles)).save(out / "cnn_sequence_silhouettes.png")
    print(df["pred_class"].value_counts().to_string())
    print(f"[cnn] prévisions sauvegardées dans {out.resolve()}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, data=True):
        if data:
            p.add_argument("--data", required=True, help="dossier contenant les archives UR Fall et les CSV de labels")
        p.add_argument("--out", default="artifacts/cnn")
        p.add_argument("--size", type=int, default=IMG_SIZE)
        p.add_argument("--depth-thr", type=float, default=120.0)
        p.add_argument("--min-area", type=int, default=150)
        p.add_argument("--max-frames", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--force", action="store_true")

    p = sub.add_parser("inspect", help="vérifier le dataset"); common(p); p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("preview", help="aperçu des silhouettes"); common(p)
    p.add_argument("--seq", nargs="*", default=None); p.set_defaults(fn=cmd_preview)
    p = sub.add_parser("train", help="entraîner le CNN et exporter les features"); common(p)
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=6); p.add_argument("--max-seqs", type=int, default=0)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("predict", help="inférence sur une séquence"); common(p, data=False)
    p.add_argument("--data", default=None, help="dossier UR Fall (utile avec --seq)")
    p.add_argument("--model", default="artifacts/cnn/model.keras")
    p.add_argument("--zip", default=None); p.add_argument("--dir", default=None)
    p.add_argument("--seq", default=None); p.set_defaults(fn=cmd_predict)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
