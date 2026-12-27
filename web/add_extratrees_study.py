import json
import os
import sys
import time
import zipfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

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

STATIC_DIR = os.path.join(ROOT_DIR, "web", "static")
ZIP_PATH = os.path.join(ROOT_DIR, "Datasets.zip")
OUT_JSON = os.path.join(STATIC_DIR, "ext_clf_study_results.json")

FIXED_R = 0.7
MAX_ROWS = 320
SEEDS = [42, 101, 202, 303, 404]
CLF_NAME = "ExtraTrees"

METHODS = [
    ("HOM", "hom", "HOM"),
    ("I-NOV", "inter", "I-NOV"),
    ("I-GUARD", "inter", "I-GUARD"),
    ("I-ADAPT", "inter", "I-ADAPT"),
    ("I-CM", "inter", "I-CM"),
    ("I-LISTEN", "inter", "I-LISTEN"),
    ("I-REL", "inter", "I-REL"),
    ("CD", "fixed", "CD"),
    ("CD+NOV", "hybrid", ("CD", "NOV")),
    ("CD+GUARD", "hybrid", ("CD", "GUARD")),
    ("STD", "fixed", "STD"),
    ("STD+NOV", "hybrid", ("STD", "NOV")),
    ("STD+GUARD", "hybrid", ("STD", "GUARD")),
]


def reflect_hybrid(env, base_mode, i_mode, seed, r=FIXED_R):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(env.n)
    covered = np.zeros(env.n, bool)
    zz, yy = [], []
    fixed = env.fixed(base_mode, r)
    for i in perm:
        g = fixed[i]
        fresh = g[~covered[g]]
        if not len(fresh):
            continue
        crng = np.random.default_rng(np.random.SeedSequence([seed, int(i), 991]))
        weights = crng.exponential(1, len(g))
        orig = (env.x[g] * weights[:, None]).sum(0) / weights.sum()
        z = cgran.arr(orig)
        if i_mode in ("NOV", "GUARD"):
            weights = weights * np.where(covered[g], 0.2, 1.0)
            z = cgran.arr((env.x[g] * weights[:, None]).sum(0) / weights.sum())
            if i_mode == "GUARD":
                cand = cgran.arr([z, env.x[fresh].mean(0), env.x[i], orig])
                own = cgran.similarity(env.x[fresh], cand).mean(0)
                opp = env.opp[i]
                other = cgran.similarity(env.x[opp], cand).max(0) if len(opp) else np.zeros(len(cand))
                value = own - 0.5 * np.maximum(0, other - own + 0.05)
                best = int(value.argmax())
                if value[best] - value[0] > 0.025:
                    z = cand[best]
        labs = env.y[g]
        hist = np.bincount(labs, minlength=env.k)
        label = int(hist.argmax())
        if hist[env.y[i]] == hist.max():
            label = int(env.y[i])
        zz.append(z)
        yy.append(label)
        covered[g] = True
        if covered.all():
            break
    return cgran.arr(zz), np.asarray(yy, dtype=int)


def style_dark_ax(ax, fig):
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, axis="y", linestyle="--", alpha=0.22, color="#64748b")


def main():
    t0 = time.time()
    with open(OUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    ds_names = data["datasets"]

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
                X, _, y, _ = train_test_split(X, y, train_size=MAX_ROWS, stratify=y, random_state=42)
            loaded.append((name, X, y))

    all_keys = ["Full Data"] + [m[0] for m in METHODS]
    scores = {k: {"bal": [], "acc": [], "f1": []} for k in all_keys}

    for di, (ds_name, X, y) in enumerate(loaded, 1):
        k_cls = int(len(np.unique(y)))
        _, cnts = np.unique(y, return_counts=True)
        strat = y if cnts.min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=42)
        lo = X_tr.min(axis=0)
        span = np.where((X_tr.max(axis=0) - lo) > 0, X_tr.max(axis=0) - lo, 1.0)
        X_tr_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_tr - lo) / span, 0))
        X_te_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_te - lo) / span, 0))

        clf = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42)
        clf.fit(np.asarray(X_tr_sc, dtype=np.float64), y_tr)
        pred = clf.predict(X_te_sc)
        scores["Full Data"]["bal"].append(balanced_accuracy_score(y_te, pred))
        scores["Full Data"]["acc"].append(accuracy_score(y_te, pred))
        scores["Full Data"]["f1"].append(f1_score(y_te, pred, average="macro", zero_division=0))

        env = cgran_inter.Interactive(X_tr_sc, y_tr, k_cls)
        for m_label, m_kind, m_arg in METHODS:
            mb, ma, mf = [], [], []
            for sd in SEEDS:
                if m_kind == "hom":
                    ref = env.reflect("HOM", sd)
                    Z, zy = ref.z, ref.labels
                elif m_kind == "fixed":
                    ref = env.reflect(m_arg, sd, FIXED_R)
                    Z, zy = ref.z, ref.labels
                elif m_kind == "inter":
                    ref = env.reflect_new(m_arg, sd)
                    Z, zy = ref.z, ref.labels
                else:
                    Z, zy = reflect_hybrid(env, m_arg[0], m_arg[1], sd, FIXED_R)
                if len(Z) == 0:
                    continue
                Z_np, zy_np = np.asarray(Z, dtype=np.float64), np.asarray(zy, dtype=int)
                if len(np.unique(zy_np)) < 2:
                    pred = np.full(len(y_te), zy_np[0], dtype=int)
                else:
                    clf = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42)
                    clf.fit(Z_np, zy_np)
                    pred = clf.predict(X_te_sc)
                mb.append(balanced_accuracy_score(y_te, pred))
                ma.append(accuracy_score(y_te, pred))
                mf.append(f1_score(y_te, pred, average="macro", zero_division=0))
            if mb:
                scores[m_label]["bal"].append(float(np.mean(mb)))
                scores[m_label]["acc"].append(float(np.mean(ma)))
                scores[m_label]["f1"].append(float(np.mean(mf)))
        if di % 5 == 0 or di == len(loaded):
            print(f"  [{di}/{len(loaded)}] {ds_name} ({time.time() - t0:.1f}s)", flush=True)

    for row in data["summary"]:
        mk = row["method"]
        b, a, f1 = scores[mk]["bal"], scores[mk]["acc"], scores[mk]["f1"]
        row["classifiers"][CLF_NAME] = {
            "balanced_accuracy": round(float(np.mean(b)), 4),
            "accuracy": round(float(np.mean(a)), 4),
            "macro_f1": round(float(np.mean(f1)), 4),
        }
    if CLF_NAME not in data["classifiers"]:
        data["classifiers"].insert(3, CLF_NAME)
    data["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Individual ExtraTrees chart
    summary = data["summary"]
    labels = [r["method"] for r in summary]
    x = np.arange(len(labels))
    hom_bal = next(r for r in summary if r["method"] == "HOM")["classifiers"][CLF_NAME]["balanced_accuracy"] * 100
    bal = [r["classifiers"][CLF_NAME]["balanced_accuracy"] * 100 for r in summary]
    acc = [r["classifiers"][CLF_NAME]["accuracy"] * 100 for r in summary]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    style_dark_ax(ax1, fig)
    style_dark_ax(ax2, fig)
    ax1.bar(x - 0.19, bal, width=0.38, color="#06b6d4", label="Balanced Acc (%)", alpha=0.95)
    ax1.bar(x + 0.19, acc, width=0.38, color="#64748b", label="Accuracy (%)", alpha=0.75)
    ax1.axhline(hom_bal, linestyle="--", linewidth=1.2, color="#facc15", alpha=0.85, label=f"HOM Bal. Acc ({hom_bal:.2f}%)")
    all_v = bal + acc
    lo_y, hi_y = min(all_v), max(all_v)
    pad = max(2.0, (hi_y - lo_y) * 0.2)
    ax1.set_ylim(max(0, lo_y - pad), min(100, hi_y + pad))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("ExtraTrees (balanced) — Balanced Accuracy vs Accuracy")
    ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    deltas = [b - hom_bal for b in bal]
    bar_cols = ["#22c55e" if dv >= 0 else "#f43f5e" for dv in deltas]
    ax2.barh(labels[::-1], deltas[::-1], color=bar_cols[::-1], alpha=0.9)
    ax2.axvline(0, color="#f8fafc", linewidth=1.0, alpha=0.7)
    ax2.set_xlabel("Δ Balanced Accuracy vs HOM (pp)")
    ax2.set_title("ExtraTrees — Gain/Loss vs Base HOM")
    ax2.tick_params(axis="y", labelsize=7.5)
    fig.suptitle(f"ExtraTrees on Interactive Granules ({data['n_datasets']} Real Datasets × {data['n_seeds']} Seeds)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_et.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)
    print(f"Done in {time.time() - t0:.1f}s! ExtraTrees added.")


if __name__ == "__main__":
    main()
