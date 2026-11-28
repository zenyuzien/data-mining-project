"""Shared helpers: data loading, 80/20 train/val split, metrics."""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = os.environ.get("FAIRDOMAIN_ROOT") or glob.glob("/home/rushi/dm/extracted/*/fairdomain")[0]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_runs")
GROUPS = ["asian", "black", "white"]


def load_table(split):
    df = pd.read_csv(os.path.join(ROOT, "data_summary.csv"))
    return df[df["use"] == split].reset_index(drop=True)


def load_images(df, split):
    folder = "Training" if split == "training" else "Testing"
    slo, oct_ = [], []
    for fn in df["filename"]:
        d = np.load(os.path.join(ROOT, folder, fn))
        slo.append(d["slo_fundus"])
        oct_.append(d["oct_fundus"])
    return np.stack(slo), np.stack(oct_)  # N,224,224 uint8 each


def split_80_20(df, seed=0):
    """80/20 stratified train/val split of the training set. Returns index arrays."""
    return train_test_split(np.arange(len(df)), test_size=0.2, stratify=df["glaucoma"], random_state=seed)


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (chosen on validation only)."""
    ts = np.unique(p)
    best, bt = -1, 0.5
    for t in ts:
        pred = p >= t
        j = (pred[y == 1].mean() if (y == 1).any() else 0) + (~pred[y == 0]).mean() - 1
        if j > best:
            best, bt = j, t
    return float(bt)


def evaluate(y_test, p_test, race_test, thr):
    pred = p_test >= thr
    r = {"auc": roc_auc_score(y_test, p_test),
         "sensitivity": float(pred[y_test == 1].mean()),
         "specificity": float((~pred[y_test == 0]).mean())}
    for g in GROUPS:
        m = race_test == g
        r[f"auc_{g}"] = roc_auc_score(y_test[m], p_test[m])
    return r


def save_run(name, y_val, p_val, y_test, p_test, race_test, extra=None):
    os.makedirs(OUT, exist_ok=True)
    thr = youden_threshold(y_val, p_val)
    r = evaluate(y_test, p_test, race_test, thr)
    r.update(name=name, threshold=thr, val_auc=roc_auc_score(y_val, p_val), **(extra or {}))
    np.savez(os.path.join(OUT, f"{name}.npz"), p_val=p_val, p_test=p_test, y_val=y_val, y_test=y_test, race_test=np.asarray(race_test).astype(str))
    json.dump(r, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r
