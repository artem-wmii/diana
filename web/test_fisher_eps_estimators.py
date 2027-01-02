"""Benchmark automatic epsilon estimators for EPS-8v-fisher (and EPS-815) on 35 real datasets."""

import json
import os
import sys
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_PATH = os.path.join(ROOT_DIR, "Datasets.zip")
ERGR_JSON = os.path.join(ROOT_DIR, "web", "static", "ergr_study_results.json")
MAX_ROWS = 320
EPS_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]


def load_real_35():
    with open(ERGR_JSON, "r", encoding="utf-8") as f:
        ergr = json.load(f)
    ds_names = [x.get("dataset") for x in ergr.get("per_dataset", []) if isinstance(x, dict) and x.get("dataset")]
    loaded = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        by_name = {os.path.basename(i.filename): i.filename for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(".csv")}
        for name in ds_names:
            zn = by_name.get(name)
            if not zn:
                continue
            with zf.open(zn) as fp:
                df = pd.read_csv(fp)
            for col in df.columns[:-1]:
                if df[col].dtype == object:
                    df[col] = LabelEncoder().fit_transform(df[col].astype(str))
                else:
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())
            X = df.iloc[:, :-1].values.astype(np.float64)
            y = LabelEncoder().fit_transform(df.iloc[:, -1].astype(str))
            if len(X) > MAX_ROWS:
                _, cnts = np.unique(y, return_counts=True)
                strat = y if cnts.min() >= 2 else None
                X, _, y, _ = train_test_split(X, y, train_size=MAX_ROWS, stratify=strat, random_state=42)
            loaded.append((name, X, y))
    return loaded


def scale_fit_transform(X_tr, X_te):
    mn = X_tr.min(axis=0)
    mx = X_tr.max(axis=0)
    valid = (mx - mn) > 0
    span = np.where(valid, mx - mn, 1.0)
    Xtr = np.where(valid, (X_tr - mn) / span, 0.0)
    Xte = np.clip(np.where(valid, (X_te - mn) / span, 0.0), 0.0, 1.0)
    return Xtr, Xte


def fisher_weights(X_tr, y_tr, classes):
    d = X_tr.shape[1]
    gm = X_tr.mean(axis=0)
    sb = np.zeros(d)
    sw = np.full(d, 1e-6)
    for c in classes:
        Xc = X_tr[y_tr == c]
        if len(Xc) > 0:
            sb += len(Xc) * (Xc.mean(axis=0) - gm) ** 2
            sw += len(Xc) * Xc.var(axis=0)
    fw = sb / sw
    return fw / (fw.mean() + 1e-9)


def predict_fisher(X_tr, y_tr, X_te, classes, fw, eps, mode="813"):
    # eps may be scalar float or 1D array of shape (d,)
    delta = np.abs(X_te[:, None, :] - X_tr[None, :, :])
    if mode == "815":
        e = np.maximum(eps, 1e-6)
        phi = np.where(delta >= e, delta, delta / e)
        w = phi.sum(axis=2)
    else:
        phi = np.where(delta >= eps, delta * (1.0 + eps), delta / (1.0 + eps))
        w = (phi * fw[None, None, :]).sum(axis=2)
    params = np.empty((len(X_te), len(classes)))
    for ci, c in enumerate(classes):
        params[:, ci] = w[:, y_tr == c].mean(axis=1)
    return classes[np.argmin(params, axis=1)]


def loo_best_eps(X_tr, y_tr, classes, fw, mode="813"):
    n = len(X_tr)
    delta = np.abs(X_tr[:, None, :] - X_tr[None, :, :])
    class_masks = [y_tr == c for c in classes]
    class_counts = np.array([int(m.sum()) for m in class_masks], dtype=np.float64)
    best_score = (-1.0, -1.0)
    best_e = 0.10

    for e in EPS_GRID:
        if mode == "815":
            phi = np.where(delta >= e, delta, delta / max(e, 1e-6))
            w = phi.sum(axis=2)
        else:
            phi = np.where(delta >= e, delta * (1.0 + e), delta / (1.0 + e))
            w = (phi * fw[None, None, :]).sum(axis=2)
        np.fill_diagonal(w, 0.0)
        params = np.empty((n, len(classes)))
        for ci, m in enumerate(class_masks):
            s = w[:, m].sum(axis=1)
            denom = np.where(m, np.maximum(1.0, class_counts[ci] - 1.0), np.maximum(1.0, class_counts[ci]))
            params[:, ci] = s / denom
        pred = classes[np.argmin(params, axis=1)]
        ba = float(balanced_accuracy_score(y_tr, pred))
        # Tie-break: normalized margin between best and 2nd-best class
        sp = np.sort(params, axis=1)
        margin = float(np.mean(sp[:, 1] - sp[:, 0]) / (np.mean(sp[:, 0]) + 1e-9)) if params.shape[1] >= 2 else 0.0
        if (ba, margin) > best_score:
            best_score = (ba, margin)
            best_e = e
    return best_e


def fisher_midpoint_eps(X_tr, y_tr, classes, fw):
    centroids = np.array([X_tr[y_tr == c].mean(axis=0) for c in classes])
    d_in = []
    d_out = []
    w_norm = fw / (fw.sum() + 1e-9)
    for i in range(len(X_tr)):
        ci = int(np.where(classes == y_tr[i])[0][0])
        own = np.abs(X_tr[i] - centroids[ci])
        d_in.append(float(np.sum(own * w_norm)))
        other = [float(np.sum(np.abs(X_tr[i] - centroids[k]) * w_norm)) for k in range(len(classes)) if k != ci]
        if other:
            d_out.append(min(other))
    est = 0.5 * (float(np.median(d_in)) + float(np.median(d_out)))
    return float(np.clip(est, 0.02, 0.60))


def contrast_j_eps(X_tr, y_tr, classes, fw):
    n = len(X_tr)
    rng = np.random.default_rng(42)
    idx = rng.choice(n, min(n, 160), replace=False)
    Xs, ys = X_tr[idx], y_tr[idx]
    delta = np.abs(Xs[:, None, :] - Xs[None, :, :])
    same = (ys[:, None] == ys[None, :])
    np.fill_diagonal(same, False)
    diff = (ys[:, None] != ys[None, :])
    if not same.any() or not diff.any():
        return 0.15
    best_j, best_e = -1.0, 0.10
    for e in EPS_GRID:
        phi = np.where(delta >= e, delta * (1.0 + e), delta / (1.0 + e))
        w = (phi * fw[None, None, :]).sum(axis=2)
        jw = float(w[diff].mean()) / (float(w[same].mean()) + 1e-9)
        if jw > best_j:
            best_j, best_e = jw, e
    return best_e


def per_attr_eps_vec(X_tr, y_tr, classes):
    d = X_tr.shape[1]
    sw = np.zeros(d)
    for c in classes:
        Xc = X_tr[y_tr == c]
        if len(Xc) > 0:
            sw += len(Xc) * Xc.var(axis=0)
    sigma_w = np.sqrt(sw / max(1, len(X_tr)))
    return np.clip(sigma_w, 0.02, 0.60)


def main():
    t0 = time.time()
    datasets = load_real_35()
    methods = [
        "fisher: fixed 0.10",
        "fisher: fixed 0.30",
        "fisher: LOO-grid",
        "fisher: midpoint",
        "fisher: J(eps)",
        "fisher: per-attr eps_a",
        "815: fixed 0.30",
        "815: LOO-grid",
    ]
    res = {m: {"bal": [], "acc": [], "f1": [], "ms": [], "eps": []} for m in methods}

    for name, X, y in datasets:
        _, cnts = np.unique(y, return_counts=True)
        strat = y if cnts.min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=42)
        Xtr, Xte = scale_fit_transform(X_tr, X_te)
        classes = np.unique(y_tr)
        fw = fisher_weights(Xtr, y_tr, classes)

        jobs = [
            ("fisher: fixed 0.10", lambda: (0.10, "813")),
            ("fisher: fixed 0.30", lambda: (0.30, "813")),
            ("fisher: LOO-grid", lambda: (loo_best_eps(Xtr, y_tr, classes, fw, "813"), "813")),
            ("fisher: midpoint", lambda: (fisher_midpoint_eps(Xtr, y_tr, classes, fw), "813")),
            ("fisher: J(eps)", lambda: (contrast_j_eps(Xtr, y_tr, classes, fw), "813")),
            ("fisher: per-attr eps_a", lambda: (per_attr_eps_vec(Xtr, y_tr, classes), "813")),
            ("815: fixed 0.30", lambda: (0.30, "815")),
            ("815: LOO-grid", lambda: (loo_best_eps(Xtr, y_tr, classes, fw, "815"), "815")),
        ]
        for label, fn in jobs:
            ts = time.perf_counter()
            ep, mode = fn()
            pred = predict_fisher(Xtr, y_tr, Xte, classes, fw, ep, mode=mode)
            ms = (time.perf_counter() - ts) * 1000.0
            res[label]["bal"].append(float(balanced_accuracy_score(y_te, pred)))
            res[label]["acc"].append(float(accuracy_score(y_te, pred)))
            res[label]["f1"].append(float(f1_score(y_te, pred, average="macro", zero_division=0)))
            res[label]["ms"].append(ms)
            res[label]["eps"].append(float(np.mean(ep)))

    rows = []
    for m in methods:
        rows.append((
            m,
            np.mean(res[m]["bal"]) * 100,
            np.mean(res[m]["acc"]) * 100,
            np.mean(res[m]["f1"]) * 100,
            np.mean(res[m]["ms"]),
            np.median(res[m]["eps"]),
        ))
    rows.sort(key=lambda r: r[1], reverse=True)

    print(f"=== EPSILON ESTIMATOR RANKING ON {len(datasets)} REAL DATASETS ({time.time()-t0:.1f}s) ===")
    print(f"{'#':>2s} | {'Estimator':24s} | {'Bal.Acc':>8s} | {'Acc':>8s} | {'Macro-F1':>8s} | {'Time(ms)':>8s} | {'Med.eps':>7s}")
    print("-" * 82)
    for i, (m, ba, ac, f1, ms, me) in enumerate(rows, 1):
        print(f"{i:2d} | {m:24s} | {ba:7.2f}% | {ac:7.2f}% | {f1:7.2f}% | {ms:8.1f} | {me:7.2f}")


if __name__ == "__main__":
    main()
