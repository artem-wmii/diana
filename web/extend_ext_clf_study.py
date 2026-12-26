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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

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

NEW_CLFS = [
    "Logistic Regression",
    "Decision Tree",
    "Gradient Boosting",
    "Naive Bayes",
    "CSG",
    "CSG-B",
    "CSG-EPS",
]

IMG_MAP = {
    "SVM (RBF)": ("ext_clf_svm.png", "#38bdf8"),
    "KNN (k=5)": ("ext_clf_knn.png", "#22c55e"),
    "Random Forest": ("ext_clf_rf.png", "#c084fc"),
    "Logistic Regression": ("ext_clf_lr.png", "#f59e0b"),
    "Decision Tree": ("ext_clf_dt.png", "#fb7185"),
    "Gradient Boosting": ("ext_clf_gb.png", "#2dd4bf"),
    "Naive Bayes": ("ext_clf_nb.png", "#94a3b8"),
    "CSG": ("ext_clf_csg.png", "#facc15"),
    "CSG-B": ("ext_clf_csgb.png", "#a3e635"),
    "CSG-EPS": ("ext_clf_csgeps.png", "#f472b6"),
}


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


def predict_clf(name, Z_np, zy_np, X_te_sc, k_cls):
    if len(np.unique(zy_np)) < 2:
        return np.full(len(X_te_sc), zy_np[0], dtype=int)
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(Z_np, zy_np)
        return clf.predict(X_te_sc)
    if name == "Decision Tree":
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(Z_np, zy_np)
        return clf.predict(X_te_sc)
    if name == "Gradient Boosting":
        clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
        clf.fit(Z_np, zy_np)
        return clf.predict(X_te_sc)
    if name == "Naive Bayes":
        clf = GaussianNB()
        clf.fit(Z_np, zy_np)
        return clf.predict(X_te_sc)
    Z_arr = cgran.arr(Z_np)
    if name == "CSG-EPS":
        sim = (np.abs(X_te_sc[:, None, :] - Z_arr[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
        idx = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(Z_arr))]
        w = np.take_along_axis(sim, idx, axis=1) + 1e-6
        return cgran.supports((idx, w), zy_np, k_cls).argmax(1)
    sim = cgran.similarity(X_te_sc, Z_arr, None)
    idx = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(Z_arr))]
    w = np.take_along_axis(sim, idx, axis=1) ** 2 + 1e-6
    if name == "CSG-B":
        return cgran_inter.balanced_support((idx, w), zy_np, k_cls).argmax(1)
    return cgran.supports((idx, w), zy_np, k_cls).argmax(1)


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

    print(f"Loaded {len(loaded)} datasets for {len(NEW_CLFS)} additional classifiers.")
    all_keys = ["Full Data"] + [m[0] for m in METHODS]
    scores = {k: {c: {"bal": [], "acc": [], "f1": []} for c in NEW_CLFS} for k in all_keys}

    for di, (ds_name, X, y) in enumerate(loaded, 1):
        try:
            k_cls = int(len(np.unique(y)))
            _, cnts = np.unique(y, return_counts=True)
            strat = y if cnts.min() >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=42)
            lo = X_tr.min(axis=0)
            span = np.where((X_tr.max(axis=0) - lo) > 0, X_tr.max(axis=0) - lo, 1.0)
            X_tr_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_tr - lo) / span, 0))
            X_te_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_te - lo) / span, 0))
            X_tr_np = np.asarray(X_tr_sc, dtype=np.float64)

            for c_name in NEW_CLFS:
                pred = predict_clf(c_name, X_tr_np, y_tr, X_te_sc, k_cls)
                scores["Full Data"][c_name]["bal"].append(balanced_accuracy_score(y_te, pred))
                scores["Full Data"][c_name]["acc"].append(accuracy_score(y_te, pred))
                scores["Full Data"][c_name]["f1"].append(f1_score(y_te, pred, average="macro", zero_division=0))

            env = cgran_inter.Interactive(X_tr_sc, y_tr, k_cls)
            for m_label, m_kind, m_arg in METHODS:
                m_bal = {c: [] for c in NEW_CLFS}
                m_acc = {c: [] for c in NEW_CLFS}
                m_f1 = {c: [] for c in NEW_CLFS}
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
                    Z_np = np.asarray(Z, dtype=np.float64)
                    zy_np = np.asarray(zy, dtype=int)
                    for c_name in NEW_CLFS:
                        pred = predict_clf(c_name, Z_np, zy_np, X_te_sc, k_cls)
                        m_bal[c_name].append(balanced_accuracy_score(y_te, pred))
                        m_acc[c_name].append(accuracy_score(y_te, pred))
                        m_f1[c_name].append(f1_score(y_te, pred, average="macro", zero_division=0))
                for c_name in NEW_CLFS:
                    if m_bal[c_name]:
                        scores[m_label][c_name]["bal"].append(float(np.mean(m_bal[c_name])))
                        scores[m_label][c_name]["acc"].append(float(np.mean(m_acc[c_name])))
                        scores[m_label][c_name]["f1"].append(float(np.mean(m_f1[c_name])))
            if di % 5 == 0 or di == len(loaded):
                print(f"  [{di}/{len(loaded)}] {ds_name} ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"  SKIP {ds_name}: {e}")

    # Merge into existing JSON
    for row in data["summary"]:
        mk = row["method"]
        for c_name in NEW_CLFS:
            b, a, f1 = scores[mk][c_name]["bal"], scores[mk][c_name]["acc"], scores[mk][c_name]["f1"]
            row["classifiers"][c_name] = {
                "balanced_accuracy": round(float(np.mean(b)) if b else 0.0, 4),
                "accuracy": round(float(np.mean(a)) if a else 0.0, 4),
                "macro_f1": round(float(np.mean(f1)) if f1 else 0.0, 4),
            }
    all_clfs = ["SVM (RBF)", "KNN (k=5)", "Random Forest"] + NEW_CLFS
    data["classifiers"] = all_clfs
    data["created_at"] = datetime.now().isoformat(timespec="seconds")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Generate individual charts for new classifiers
    summary = data["summary"]
    labels = [r["method"] for r in summary]
    x = np.arange(len(labels))
    hom_row = next(r for r in summary if r["method"] == "HOM")

    for clf_name in NEW_CLFS:
        out_png, col = IMG_MAP[clf_name]
        bal = [r["classifiers"][clf_name]["balanced_accuracy"] * 100 for r in summary]
        acc = [r["classifiers"][clf_name]["accuracy"] * 100 for r in summary]
        hom_bal = hom_row["classifiers"][clf_name]["balanced_accuracy"] * 100
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
        style_dark_ax(ax1, fig)
        style_dark_ax(ax2, fig)
        ax1.bar(x - 0.19, bal, width=0.38, color=col, label="Balanced Acc (%)", alpha=0.95)
        ax1.bar(x + 0.19, acc, width=0.38, color="#64748b", label="Accuracy (%)", alpha=0.75)
        ax1.axhline(hom_bal, linestyle="--", linewidth=1.2, color="#facc15", alpha=0.85, label=f"HOM Bal. Acc ({hom_bal:.2f}%)")
        all_v = bal + acc
        lo, hi = min(all_v), max(all_v)
        pad = max(2.0, (hi - lo) * 0.2)
        ax1.set_ylim(max(0, lo - pad), min(100, hi + pad))
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
        ax1.set_ylabel("Score (%)")
        ax1.set_title(f"{clf_name} — Balanced Accuracy vs Accuracy")
        ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        deltas = [b - hom_bal for b in bal]
        bar_cols = ["#22c55e" if dv >= 0 else "#f43f5e" for dv in deltas]
        ax2.barh(labels[::-1], deltas[::-1], color=bar_cols[::-1], alpha=0.9)
        ax2.axvline(0, color="#f8fafc", linewidth=1.0, alpha=0.7)
        ax2.set_xlabel("Δ Balanced Accuracy vs HOM (pp)")
        ax2.set_title(f"{clf_name} — Gain/Loss vs Base HOM")
        ax2.tick_params(axis="y", labelsize=7.5)
        fig.suptitle(f"{clf_name} on Interactive Granules ({data['n_datasets']} Real Datasets × {data['n_seeds']} Seeds)", color="#f8fafc", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(STATIC_DIR, out_png), dpi=130, facecolor="#0f172a")
        plt.close(fig)

    print(f"Done in {time.time() - t0:.1f}s! All 10 classifiers saved.")


if __name__ == "__main__":
    main()
