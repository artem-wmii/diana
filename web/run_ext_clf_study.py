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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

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
ERGR_JSON = os.path.join(STATIC_DIR, "ergr_study_results.json")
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

CLF_NAMES = ["SVM (RBF)", "KNN (k=5)", "Random Forest"]


def make_clf(name, n_train):
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", random_state=42)
    if name == "KNN (k=5)":
        return KNeighborsClassifier(n_neighbors=min(5, max(1, n_train)))
    return RandomForestClassifier(n_estimators=100, random_state=42)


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


def load_real_datasets():
    with open(ERGR_JSON, "r", encoding="utf-8") as f:
        ergr = json.load(f)
    pd_obj = ergr.get("per_dataset", [])
    if isinstance(pd_obj, dict):
        ds_names = list(pd_obj.keys())
    elif isinstance(pd_obj, list):
        ds_names = [x.get("dataset") or x.get("name") for x in pd_obj if isinstance(x, dict)]
    else:
        ds_names = ergr.get("datasets", [])
    ds_names = [n for n in ds_names if n]
    loaded = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        by_stem = {}
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".csv"):
                continue
            stem = os.path.splitext(os.path.basename(info.filename))[0]
            by_stem[stem] = info.filename
            by_stem[os.path.basename(info.filename)] = info.filename
        for name in ds_names:
            zname = by_stem.get(name) or by_stem.get(os.path.splitext(name)[0])
            if not zname:
                continue
            with zf.open(zname) as fp:
                df = pd.read_csv(fp)
            if df.shape[0] < 15 or df.shape[1] < 2:
                continue
            for col in df.columns[:-1]:
                if df[col].dtype == object:
                    df[col] = LabelEncoder().fit_transform(df[col].astype(str))
                else:
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())
            X = df.iloc[:, :-1].values.astype(np.float64)
            y = LabelEncoder().fit_transform(df.iloc[:, -1].astype(str))
            if len(np.unique(y)) < 2:
                continue
            if len(X) > MAX_ROWS:
                X, _, y, _ = train_test_split(X, y, train_size=MAX_ROWS, stratify=y, random_state=42)
            loaded.append((name, X, y))
    return loaded


def main():
    t0 = time.time()
    datasets = load_real_datasets()
    print(f"Loaded {len(datasets)} real datasets.")

    all_keys = ["Full Data"] + [m[0] for m in METHODS]
    scores = {
        k: {c: {"bal": [], "acc": [], "f1": []} for c in CLF_NAMES}
        for k in all_keys
    }
    reductions = {k: [] for k in all_keys}

    for di, (ds_name, X, y) in enumerate(datasets, 1):
        try:
            k_cls = int(len(np.unique(y)))
            # Use a fixed stratified split per dataset, average granulation over SEEDS
            _, cnts = np.unique(y, return_counts=True)
            strat = y if cnts.min() >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=42)
            lo = X_tr.min(axis=0)
            span = np.where((X_tr.max(axis=0) - lo) > 0, X_tr.max(axis=0) - lo, 1.0)
            X_tr_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_tr - lo) / span, 0))
            X_te_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo) > 0, (X_te - lo) / span, 0))

            # Full Data baseline
            for c_name in CLF_NAMES:
                clf = make_clf(c_name, len(X_tr_sc))
                clf.fit(X_tr_sc, y_tr)
                pred = clf.predict(X_te_sc)
                scores["Full Data"][c_name]["bal"].append(balanced_accuracy_score(y_te, pred))
                scores["Full Data"][c_name]["acc"].append(accuracy_score(y_te, pred))
                scores["Full Data"][c_name]["f1"].append(f1_score(y_te, pred, average="macro", zero_division=0))
            reductions["Full Data"].append(0.0)

            env = cgran_inter.Interactive(X_tr_sc, y_tr, k_cls)

            for m_label, m_kind, m_arg in METHODS:
                m_red = []
                m_bal = {c: [] for c in CLF_NAMES}
                m_acc = {c: [] for c in CLF_NAMES}
                m_f1 = {c: [] for c in CLF_NAMES}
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
                        base_m, i_m = m_arg
                        Z, zy = reflect_hybrid(env, base_m, i_m, sd, FIXED_R)

                    if len(Z) == 0:
                        continue
                    m_red.append(100.0 * (1.0 - len(Z) / max(1, len(X_tr_sc))))
                    Z_np = np.asarray(Z, dtype=np.float64)
                    zy_np = np.asarray(zy, dtype=int)
                    for c_name in CLF_NAMES:
                        if len(np.unique(zy_np)) < 2:
                            pred = np.full(len(y_te), zy_np[0], dtype=int)
                        else:
                            clf = make_clf(c_name, len(Z_np))
                            clf.fit(Z_np, zy_np)
                            pred = clf.predict(X_te_sc)
                        m_bal[c_name].append(balanced_accuracy_score(y_te, pred))
                        m_acc[c_name].append(accuracy_score(y_te, pred))
                        m_f1[c_name].append(f1_score(y_te, pred, average="macro", zero_division=0))

                if m_red:
                    reductions[m_label].append(float(np.mean(m_red)))
                    for c_name in CLF_NAMES:
                        scores[m_label][c_name]["bal"].append(float(np.mean(m_bal[c_name])))
                        scores[m_label][c_name]["acc"].append(float(np.mean(m_acc[c_name])))
                        scores[m_label][c_name]["f1"].append(float(np.mean(m_f1[c_name])))

            if di % 5 == 0 or di == len(datasets):
                print(f"  [{di}/{len(datasets)}] {ds_name} ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"  SKIP {ds_name}: {e}")

    summary = []
    for k in all_keys:
        row = {
            "method": k,
            "reduction_pct": round(float(np.mean(reductions[k])) if reductions[k] else 0.0, 2),
            "classifiers": {},
        }
        for c_name in CLF_NAMES:
            b = scores[k][c_name]["bal"]
            a = scores[k][c_name]["acc"]
            f1 = scores[k][c_name]["f1"]
            row["classifiers"][c_name] = {
                "balanced_accuracy": round(float(np.mean(b)) if b else 0.0, 4),
                "accuracy": round(float(np.mean(a)) if a else 0.0, 4),
                "macro_f1": round(float(np.mean(f1)) if f1 else 0.0, 4),
            }
        summary.append(row)

    # Chart 1: Collective Balanced Accuracy grouped bar chart
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    style_dark_ax(ax, fig)
    labels = [r["method"] for r in summary]
    x = np.arange(len(labels))
    w = 0.26
    colors = {"SVM (RBF)": "#38bdf8", "KNN (k=5)": "#22c55e", "Random Forest": "#c084fc"}
    all_vals = []
    for ci, c_name in enumerate(CLF_NAMES):
        vals = [r["classifiers"][c_name]["balanced_accuracy"] * 100 for r in summary]
        all_vals.extend(vals)
        ax.bar(x + (ci - 1) * w, vals, width=w, color=colors[c_name], label=c_name, alpha=0.92)
    lo_y, hi_y = min(all_vals), max(all_vals)
    pad = max(2.0, (hi_y - lo_y) * 0.22)
    ax.set_ylim(max(0, lo_y - pad), min(100, hi_y + pad))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Balanced Accuracy (%)")
    ax.set_title(f"External Classifiers on Interactive Granules ({len(datasets)} Real Datasets × {len(SEEDS)} Seeds)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_collective.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)

    # Chart 2: Delta Balanced Accuracy vs HOM
    hom_row = next(r for r in summary if r["method"] == "HOM")
    inter_labels = ["I-NOV", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN", "I-REL"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    style_dark_ax(ax, fig)
    xi = np.arange(len(inter_labels))
    for ci, c_name in enumerate(CLF_NAMES):
        base = hom_row["classifiers"][c_name]["balanced_accuracy"] * 100
        deltas = [
            next(r for r in summary if r["method"] == m)["classifiers"][c_name]["balanced_accuracy"] * 100 - base
            for m in inter_labels
        ]
        ax.bar(xi + (ci - 1) * 0.26, deltas, width=0.26, color=colors[c_name], label=c_name, alpha=0.92)
    ax.axhline(0, color="#f8fafc", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xi)
    ax.set_xticklabels(inter_labels, fontsize=9)
    ax.set_ylabel("Δ Balanced Accuracy vs HOM (pp)")
    ax.set_title("Effect of Interactive Mechanisms vs Base HOM (Percentage Points)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_delta_hom.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)

    # Chart 3: Balanced Accuracy vs Reduction scatter
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    style_dark_ax(ax, fig)
    markers = {"SVM (RBF)": "o", "KNN (k=5)": "s", "Random Forest": "^"}
    for c_name in CLF_NAMES:
        xs = [r["reduction_pct"] for r in summary]
        ys = [r["classifiers"][c_name]["balanced_accuracy"] * 100 for r in summary]
        ax.scatter(xs, ys, s=55, marker=markers[c_name], facecolors="none", edgecolors=colors[c_name], linewidths=1.5, label=c_name)
    for r in summary:
        best_y = max(r["classifiers"][c]["balanced_accuracy"] * 100 for c in CLF_NAMES)
        ax.annotate(r["method"], (r["reduction_pct"], best_y), textcoords="offset points", xytext=(4, 4), fontsize=7.0, color="#cbd5e1")
    ax.set_xlabel("Object Reduction (%)")
    ax.set_ylabel("Mean Balanced Accuracy (%)")
    ax.set_title("Accuracy vs Object Reduction Trade-off Across External Classifiers")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.22, color="#64748b")
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_tradeoff.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_datasets": len(datasets),
        "datasets": [d[0] for d in datasets],
        "n_seeds": len(SEEDS),
        "fixed_radius": FIXED_R,
        "classifiers": CLF_NAMES,
        "summary": summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Done in {time.time() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
