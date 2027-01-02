"""Benchmark all 17 AutoML classifiers across the 35 real datasets from Datasets.zip."""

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
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
CGRAN_DIR = os.path.join(os.path.dirname(ROOT_DIR), "c-granules", "summary", "code")
if CGRAN_DIR not in sys.path:
    sys.path.insert(0, CGRAN_DIR)
FOLLOWUP_DIR = os.path.join(ROOT_DIR, "ergr_revised", "ERGR_consolidated_revised", "code", "followup")
if os.path.isdir(FOLLOWUP_DIR) and FOLLOWUP_DIR not in sys.path:
    sys.path.insert(0, FOLLOWUP_DIR)

import granules as cgran
import interactive as cgran_inter
from web.server import get_classifier

ZIP_PATH = os.path.join(ROOT_DIR, "Datasets.zip")
ERGR_JSON = os.path.join(ROOT_DIR, "web", "static", "ergr_study_results.json")
OUT_JSON = os.path.join(ROOT_DIR, "web", "static", "automl_35_benchmark.json")
MAX_ROWS = 320

SKLEARN_AND_EPS = [
    "random forest",
    "extra trees",
    "logistic regression",
    "svm",
    "knn",
    "decision tree",
    "gradient boosting",
    "naive bayes",
    "eps-811",
    "eps-813",
    "eps-815",
    "eps-904",
    "eps-9v-dist",
    "eps-8v-fisher",
]
CSG_NAMES = ["CSG", "CSG-B", "CSG-EPS"]
ALL_CLFS = SKLEARN_AND_EPS + CSG_NAMES


def load_real_35():
    with open(ERGR_JSON, "r", encoding="utf-8") as f:
        ergr = json.load(f)
    pd_obj = ergr.get("per_dataset", [])
    ds_names = [x.get("dataset") for x in pd_obj if isinstance(x, dict) and x.get("dataset")]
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


def main():
    t0 = time.time()
    datasets = load_real_35()
    print(f"Loaded {len(datasets)} real datasets (MAX_ROWS={MAX_ROWS}, 1x 70/30 stratified split).", flush=True)

    stats = {c: {"bal": [], "acc": [], "f1": [], "ms": [], "wins": 0} for c in ALL_CLFS}
    for di, (ds_name, X, y) in enumerate(datasets, 1):
        _, cnts = np.unique(y, return_counts=True)
        strat = y if cnts.min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=42)
        ds_bal = {}

        for name in SKLEARN_AND_EPS:
            ts = time.perf_counter()
            _, clf = get_classifier(name)
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            ms = (time.perf_counter() - ts) * 1000.0
            ba = float(balanced_accuracy_score(y_te, pred))
            stats[name]["bal"].append(ba)
            stats[name]["acc"].append(float(accuracy_score(y_te, pred)))
            stats[name]["f1"].append(float(f1_score(y_te, pred, average="macro", zero_division=0)))
            stats[name]["ms"].append(ms)
            ds_bal[name] = ba

        lo = X_tr.min(axis=0)
        span = np.where((X_tr.max(axis=0) - lo) > 0, X_tr.max(axis=0) - lo, 1.0)
        X_tr_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_tr - lo) / span, 0))
        X_te_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_te - lo) / span, 0))
        k_cls = int(len(np.unique(y)))
        for cname in CSG_NAMES:
            ts = time.perf_counter()
            if cname == "CSG-EPS":
                sim = (np.abs(X_te_sc[:, None, :] - X_tr_sc[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
                idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                w_n = np.take_along_axis(sim, idx_n, axis=1) + 1e-6
            else:
                sim = cgran.similarity(X_te_sc, X_tr_sc, None)
                idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                w_n = np.take_along_axis(sim, idx_n, axis=1) ** 2 + 1e-6
            if cname == "CSG-B":
                pred = cgran_inter.balanced_support((idx_n, w_n), y_tr, k_cls).argmax(1)
            else:
                pred = cgran.supports((idx_n, w_n), y_tr, k_cls).argmax(1)
            ms = (time.perf_counter() - ts) * 1000.0
            ba = float(balanced_accuracy_score(y_te, pred))
            stats[cname]["bal"].append(ba)
            stats[cname]["acc"].append(float(accuracy_score(y_te, pred)))
            stats[cname]["f1"].append(float(f1_score(y_te, pred, average="macro", zero_division=0)))
            stats[cname]["ms"].append(ms)
            ds_bal[cname] = ba

        best_ba = max(ds_bal.values())
        for cname, ba in ds_bal.items():
            if abs(ba - best_ba) < 1e-9:
                stats[cname]["wins"] += 1

    ranking = []
    for c in ALL_CLFS:
        ranking.append({
            "classifier": c,
            "mean_balanced_acc": round(float(np.mean(stats[c]["bal"])), 4),
            "mean_accuracy": round(float(np.mean(stats[c]["acc"])), 4),
            "mean_macro_f1": round(float(np.mean(stats[c]["f1"])), 4),
            "mean_time_ms": round(float(np.mean(stats[c]["ms"])), 1),
            "wins": stats[c]["wins"],
        })
    ranking.sort(key=lambda r: r["mean_balanced_acc"], reverse=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"n_datasets": len(datasets), "max_rows": MAX_ROWS, "ranking": ranking}, f, indent=2)

    print(f"\n=== ALL {len(ALL_CLFS)} AUTOML CLASSIFIERS ON {len(datasets)} REAL DATASETS ({time.time() - t0:.1f}s) ===")
    print(f"{'#':>2s} | {'Classifier':20s} | {'Bal.Acc':>8s} | {'Acc':>8s} | {'Macro-F1':>8s} | {'Time(ms)':>8s} | {'#1 Wins':>7s}")
    print("-" * 80)
    for i, r in enumerate(ranking, 1):
        print(
            f"{i:2d} | {r['classifier']:20s} | {r['mean_balanced_acc']*100:7.2f}% | "
            f"{r['mean_accuracy']*100:7.2f}% | {r['mean_macro_f1']*100:7.2f}% | "
            f"{r['mean_time_ms']:8.1f} | {r['wins']:7d}"
        )


if __name__ == "__main__":
    main()
