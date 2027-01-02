"""Vectorized benchmark of Artiemjew's epsilon-classifiers (series 8, series 9, and improved variants)."""

import math
import os
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "DATA")
ZIP_PATH = os.path.join(ROOT_DIR, "Datasets.zip")

EPS_GRID = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]


def minmax_train_test(X_tr, X_te, clip=True):
    mn = X_tr.min(axis=0)
    mx = X_tr.max(axis=0)
    span = np.where((mx - mn) > 0, mx - mn, 1.0)
    X_tr_n = np.where((mx - mn) > 0, (X_tr - mn) / span, 0.0)
    X_te_n = np.where((mx - mn) > 0, (X_te - mn) / span, 0.0)
    if clip:
        X_te_n = np.clip(X_te_n, 0.0, 1.0)
    return X_tr_n, X_te_n


def predict_eps_variant(X_tr_n, y_tr, X_te_n, variant, eps=0.15):
    """Exact vectorized implementation of 811-815, 901-904, and 4 new regularized variants."""
    n_tr, d = X_tr_n.shape
    classes = np.unique(y_tr)
    eps = max(float(eps), 1e-6)
    # Pairwise normalized distance tensor: (n_te, n_tr, d)
    delta = np.abs(X_te_n[:, None, :] - X_tr_n[None, :, :])

    if variant == "811":
        w = delta.sum(axis=2)
    elif variant == "812":
        phi = np.where(delta >= eps, delta * (1.0 + eps), delta)
        w = phi.sum(axis=2)
    elif variant == "812v2":
        phi = np.where(delta >= eps, delta * ((1.0 + eps) / eps), delta * (1.0 / eps))
        w = phi.sum(axis=2)
    elif variant == "813":
        phi = np.where(delta >= eps, delta * (1.0 + eps), delta * (1.0 / (1.0 + eps)))
        w = phi.sum(axis=2)
    elif variant == "814":
        phi = np.where(delta >= eps, delta * (eps + delta), delta / eps)
        w = phi.sum(axis=2)
    elif variant == "815":
        phi = np.where(delta >= eps, delta, delta / eps)
        w = phi.sum(axis=2)
    elif variant in ("901", "902", "903", "904"):
        # Exact notebook definition: row index i = 0..n_tr-1
        idx = np.arange(n_tr, dtype=np.float64)
        if variant == "901":
            m = 1.0 + eps + np.sin(np.radians(idx) * 0.1 * eps)
        elif variant == "902":
            m = 1.0 + eps + np.abs(np.sin(np.radians(idx) * eps))
        elif variant == "903":
            m = 1.0 + eps + np.sin(np.radians(idx))
        else:
            m = 1.0 + eps + np.abs(np.sin(np.radians(idx) * 2.0))
        m_safe = np.where(np.abs(m) < 1e-6, 1e-6, m)[None, :, None]
        phi = np.where(delta >= eps, delta * m_safe, delta / m_safe)
        w = phi.sum(axis=2)
    elif variant == "813-fix-attr":
        # Variant A: attribute-indexed bounded modulation (fixes row-order dependence & division blow-up)
        j = np.arange(d, dtype=np.float64)
        m = (1.0 + eps + 0.5 * np.abs(np.sin(np.radians(j * 15.0 + 10.0))))[None, None, :]
        phi = np.where(delta >= eps, delta * m, delta / m)
        w = phi.sum(axis=2)
    elif variant == "8v-smooth":
        # Variant B: smooth tanh reward/penalty transition around epsilon
        scale = max(0.05, eps * 0.5)
        m = 1.0 + eps * np.tanh((delta - eps) / scale)
        w = (delta * m).sum(axis=2)
    elif variant == "9v-dist":
        # Variant C: order-invariant distance-driven sinusoidal modulation
        m = 1.0 + eps * np.sin(np.pi * np.clip(delta, 0.0, 1.0))
        phi = np.where(delta >= eps, delta * m, delta / m)
        w = phi.sum(axis=2)
    elif variant == "8v-huber":
        # Variant D: bounded-penalty Huber-like distance (outlier regularization) + 813 reward
        cap = 0.75
        dc = np.minimum(delta, cap) + 0.25 * np.maximum(0.0, delta - cap)
        phi = np.where(delta >= eps, dc * (1.0 + eps), dc / (1.0 + eps))
        w = phi.sum(axis=2)
    elif variant == "8v-fisher":
        # Variant E: 813 weighted by training-fold Fisher/variance ratio per attribute
        global_mean = X_tr_n.mean(axis=0)
        sb = np.zeros(d)
        sw = np.zeros(d) + 1e-6
        for c in classes:
            Xc = X_tr_n[y_tr == c]
            sb += len(Xc) * (Xc.mean(axis=0) - global_mean) ** 2
            sw += len(Xc) * Xc.var(axis=0)
        fw = sb / sw
        fw = fw / (fw.mean() + 1e-9)
        phi = np.where(delta >= eps, delta * (1.0 + eps), delta / (1.0 + eps))
        w = (phi * fw[None, None, :]).sum(axis=2)
    else:
        raise ValueError(variant)

    # Class-mean Param(c) = mean_{v in class c} w(u, v) — exact match to notebook!
    params = np.empty((len(X_te_n), len(classes)), dtype=np.float64)
    for ci, c in enumerate(classes):
        params[:, ci] = w[:, y_tr == c].mean(axis=1)
    return classes[np.argmin(params, axis=1)]


def load_datasets():
    out = []
    # Load from DATA/
    for fname in ("australian.dat", "heart.dat", "diabetes.dat", "cancerwisconsin.dat", "hepatitis-filled.dat"):
        p = os.path.join(DATA_DIR, fname)
        if not os.path.isfile(p):
            continue
        try:
            df = pd.read_csv(p, sep=r"\s+", header=None)
            if df.shape[1] < 2:
                df = pd.read_csv(p)
            for col in df.columns[:-1]:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median() if pd.api.types.is_numeric_dtype(df[col]) else 0)
            X = df.iloc[:, :-1].values.astype(np.float64)
            y = LabelEncoder().fit_transform(df.iloc[:, -1].astype(str))
            out.append((os.path.splitext(fname)[0], X, y))
        except Exception as e:
            print("skip DATA", fname, e)

    # Supplement from Datasets.zip to broaden benchmark
    want_zip = {"banknote.csv", "ionosfera.csv", "sonar.csv", "wine.csv", "diabetes.csv", "cancerwisconsin.csv", "credit.csv"}
    existing_names = {n for n, _, _ in out}
    if os.path.isfile(ZIP_PATH):
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            for info in zf.infolist():
                bn = os.path.basename(info.filename).lower()
                stem = os.path.splitext(bn)[0]
                if bn in want_zip and stem not in existing_names:
                    with zf.open(info.filename) as fp:
                        df = pd.read_csv(fp)
                    for col in df.columns[:-1]:
                        if df[col].dtype == object:
                            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
                        else:
                            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())
                    X = df.iloc[:, :-1].values.astype(np.float64)
                    y = LabelEncoder().fit_transform(df.iloc[:, -1].astype(str))
                    if len(X) > 350:
                        rng = np.random.default_rng(42)
                        idx = rng.choice(len(X), 350, replace=False)
                        X, y = X[idx], y[idx]
                    out.append((stem, X, y))
                    existing_names.add(stem)
    return out


def main():
    t0 = time.time()
    datasets = load_datasets()
    print(f"Loaded {len(datasets)} datasets:", [n for n, _, _ in datasets])

    orig_8 = ["811", "812", "812v2", "813", "814", "815"]
    orig_9 = ["901", "902", "903", "904"]
    new_v = ["813-fix-attr", "8v-smooth", "9v-dist", "8v-huber", "8v-fisher"]
    all_eps_variants = orig_8 + orig_9 + new_v
    baselines = ["KNN-5", "SVM-RBF", "RF-100"]

    res_def = {m: [] for m in all_eps_variants + baselines}
    res_best = {m: [] for m in all_eps_variants}
    best_eps_log = {m: [] for m in all_eps_variants}

    for name, X, y in datasets:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_def = {m: [] for m in all_eps_variants + baselines}
        fold_eps = {m: {e: [] for e in EPS_GRID} for m in all_eps_variants}

        for tr, te in skf.split(X, y):
            X_tr_n, X_te_n = minmax_train_test(X[tr], X[te], clip=True)
            y_tr, y_te = y[tr], y[te]

            # Baselines
            for bm, clf in [
                ("KNN-5", KNeighborsClassifier(n_neighbors=5)),
                ("SVM-RBF", make_pipeline(StandardScaler(), SVC(random_state=42))),
                ("RF-100", RandomForestClassifier(n_estimators=100, random_state=42)),
            ]:
                clf.fit(X[tr], y_tr)
                fold_def[bm].append(balanced_accuracy_score(y_te, clf.predict(X[te])))

            # Epsilon variants
            for v in all_eps_variants:
                for e in EPS_GRID:
                    pred = predict_eps_variant(X_tr_n, y_tr, X_te_n, v, eps=e)
                    ba = balanced_accuracy_score(y_te, pred)
                    fold_eps[v][e].append(ba)
                    if abs(e - 0.15) < 1e-9:
                        fold_def[v].append(ba)

        for m in all_eps_variants + baselines:
            res_def[m].append(float(np.mean(fold_def[m])))
        for m in all_eps_variants:
            means = {e: float(np.mean(fold_eps[m][e])) for e in EPS_GRID}
            be = max(means, key=means.get)
            res_best[m].append(means[be])
            best_eps_log[m].append(be)

    print(f"\n=== 5-FOLD STRATIFIED CV MEAN BALANCED ACCURACY ACROSS {len(datasets)} DATASETS ===")
    print(f"{'Method':14s} | {'eps=0.15':>8s} | {'Best eps':>8s} | {'Typ. eps':>8s}")
    print("-" * 48)
    for m in all_eps_variants:
        d_ba = np.mean(res_def[m]) * 100
        b_ba = np.mean(res_best[m]) * 100
        med_e = float(np.median(best_eps_log[m]))
        print(f"{m:14s} | {d_ba:7.2f}% | {b_ba:7.2f}% | {med_e:8.2f}")
    print("-" * 48)
    for bm in baselines:
        print(f"{bm:14s} | {np.mean(res_def[bm])*100:7.2f}% |      --- |      ---")

    # Also test row-order sensitivity of 903 vs 9v-dist on heart.dat
    print("\n=== PERMUTATION-ORDER SENSITIVITY CHECK (heart.dat, 10 shuffles, eps=0.15) ===")
    for name, X, y in datasets:
        if name == "heart":
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            tr, te = next(skf.split(X, y))
            X_tr_n, X_te_n = minmax_train_test(X[tr], X[te], clip=True)
            for v in ("813", "901", "902", "903", "904", "9v-dist", "8v-fisher"):
                vals = []
                for sd in range(10):
                    p = np.random.default_rng(sd).permutation(len(tr))
                    pred = predict_eps_variant(X_tr_n[p], y[tr][p], X_te_n, v, eps=0.15)
                    vals.append(balanced_accuracy_score(y[te], pred) * 100)
                print(f"  {v:10s}: mean={np.mean(vals):5.2f}%, std={np.std(vals):.2f}% (min={np.min(vals):5.2f}%, max={np.max(vals):5.2f}%)")
            break
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
