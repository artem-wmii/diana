import json
import os
import sys
import zipfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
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
DATA_DIR = os.path.join(ROOT_DIR, "DATA")
ZIP_PATH = os.path.join(ROOT_DIR, "Datasets.zip")
OUT_JSON = os.path.join(STATIC_DIR, "ergr_study_results.json")

N_SEEDS = 50
SEEDS = [42 + i * 17 for i in range(N_SEEDS)]
FIXED_R = 0.7
MAX_ROWS = 320


def style_dark_ax(ax, fig):
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, axis="y", linestyle="--", alpha=0.22, color="#64748b")


def reflect_fixed_interactive(env, base_mode, i_mode, seed, r):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(env.n)
    cover = np.zeros(env.n, bool)
    items = []
    fixed = env.fixed(base_mode, r)
    draws = np.random.default_rng(np.random.SeedSequence([seed, 991])).exponential(1, env.n)
    for i in perm:
        g = fixed[i]
        f = g[~cover[g]]
        if len(f) == 0:
            continue
        w = draws[g].copy()
        if i_mode in ("NOV", "CM", "LISTEN"):
            w *= np.where(cover[g], 0.2, 1.0)
        z = cgran.arr(np.average(env.x[g], axis=0, weights=w))
        labs = env.y[g]
        hist = np.bincount(labs, minlength=env.k)
        c = int(hist.argmax())
        if hist[env.y[i]] == hist.max():
            c = int(env.y[i])
        items.append(dict(center=int(i), members=g, fresh=f, z=z, label=c))
        cover[g] = True
        if cover.all():
            break

    if i_mode in ("CM", "LISTEN") and len(items) > 0:
        Z = cgran.arr([it["z"] for it in items])
        labels = np.array([it["label"] for it in items])
        mat = cgran.similarity(Z, Z)
        orig = items
        items = []
        for j, it in enumerate(orig):
            i = it["center"]; f = it["fresh"]; z = it["z"]; c = it["label"]
            other = np.flatnonzero(labels != c)
            other = other[np.argsort(-mat[j, other], kind="stable")[:3]]
            witnesses = cgran.arr(np.concatenate((Z[other], env.x[env.opp[i]]), axis=0)) if len(other) else cgran.arr(env.x[env.opp[i]])
            if len(witnesses) == 0:
                items.append(it)
                continue
            own = cgran.similarity(env.x[f], z[None, :])[:, 0]
            opp = cgran.similarity(env.x[f], witnesses).max(1)
            margin = own - opp
            risky = margin < 0.025
            if i_mode == "CM" and risky.any():
                cands = cgran.arr([z, env.x[f].mean(0), env.x[f[np.argmin(margin)]], env.x[i]])
                s = cgran.similarity(env.x[f], cands)
                o = cgran.similarity(witnesses, cands).max(0)
                obj = 0.7 * s.mean(0) + 0.3 * np.quantile(s, 0.25, axis=0) - 0.5 * np.maximum(0, o - s.mean(0) + 0.025)
                ix = int(obj.argmax())
                if obj[ix] > obj[0] + 0.005:
                    it["z"] = cands[ix]
            if i_mode == "LISTEN" and len(f) >= 3 and env.freq[c] < env.n / env.k and risky.any() and (~risky).any():
                for mask in (~risky, risky):
                    ff = f[mask]
                    mu = ff_mean = env.x[ff].mean(0)
                    center = int(ff[np.argmin(np.abs(env.x[ff] - mu).mean(1))])
                    items.append(dict(center=center, members=ff, fresh=ff, z=cgran.arr(ff_mean), label=c))
                continue
            items.append(it)

    zz, yy, qq = [], [], []
    for it in items:
        f = it["fresh"]; z = it["z"]
        diff = np.abs(env.x[f] - z)
        qq.append((diff <= np.float32(cgran.EPS)).mean(0).astype(np.float32))
        zz.append(z); yy.append(it["label"])
    z_arr = cgran.arr(zz)
    return cgran.Reflection(z_arr, np.asarray(yy, dtype=int), np.zeros(len(zz), dtype=int), cgran.arr(qq), {"n_proto": len(zz), "reduction": 1.0 - len(zz) / max(1, env.n)}, [])


def load_csv_xy(path):
    df = pd.read_csv(path)
    if df.shape[1] < 2 or len(df) < 25:
        return None
    if len(df) > MAX_ROWS:
        df = df.sample(n=MAX_ROWS, random_state=42).reset_index(drop=True)
    X_df = df.iloc[:, :-1].copy()
    for c in X_df.columns:
        if not pd.api.types.is_numeric_dtype(X_df[c]):
            X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))
    X = X_df.fillna(X_df.median(numeric_only=True)).fillna(0).values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df.iloc[:, -1].astype(str).values)
    if len(le.classes_) < 2:
        return None
    return X, y, len(le.classes_)


def main():
    existing = json.load(open(OUT_JSON, encoding="utf-8"))
    synth_skip = {"data0.csv", "data5.csv", "data10.csv", "data25.csv", "data50.csv"}
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        csv_names = sorted(n for n in z.namelist() if n.lower().endswith(".csv") and os.path.basename(n) not in synth_skip)

    new_variants = [
        ("STD-B", "STD", "NONE", FIXED_R, True),
        ("STD+CM", "STD", "CM", FIXED_R, False),
        ("CD-B", "CD", "NONE", FIXED_R, True),
        ("CD+CM", "CD", "CM", FIXED_R, False),
        ("CD+LISTEN", "CD", "LISTEN", FIXED_R, False),
        ("CD+LISTEN-B", "CD", "LISTEN", FIXED_R, True),
    ]

    agg = {lbl: {"acc": [], "bal_acc": [], "red": []} for lbl, _, _, _, _ in new_variants}
    iter_agg = {lbl: [] for lbl, _, _, _, _ in new_variants}

    for idx, fname in enumerate(csv_names, 1):
        path = os.path.join(DATA_DIR, os.path.basename(fname))
        if not os.path.isfile(path):
            continue
        parsed = load_csv_xy(path)
        if parsed is None:
            continue
        X, y, k = parsed
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
        env = cgran_inter.Interactive(X_tr_sc, y_tr, k)
        for lbl, bm, im, rv, use_bal in new_variants:
            P_list, reds = [], []
            for s in SEEDS:
                R = reflect_fixed_interactive(env, bm, im, s, rv)
                if use_bal:
                    nei = cgran.neighbors(X_te_sc, R, memory=True)
                    P_list.append(cgran_inter.balanced_support(nei, R.labels, k))
                else:
                    P_list.append(cgran.predict(X_te_sc, R, k, memory=True))
                reds.append(R.measures["reduction"])
            P = np.asarray(P_list)
            cum_p = np.cumsum(P, axis=0) / np.arange(1, N_SEEDS + 1)[:, None, None]
            curve_bal = [float(balanced_accuracy_score(y_te, cum_p[t].argmax(1))) for t in range(N_SEEDS)]
            iter_agg[lbl].append(curve_bal)
            preds = cum_p[-1].argmax(1)
            agg[lbl]["acc"].append(float(accuracy_score(y_te, preds)))
            agg[lbl]["bal_acc"].append(float(curve_bal[-1]))
            agg[lbl]["red"].append(float(np.mean(reds)))
        print(f"[{idx}/{len(csv_names)}] {fname} OK", flush=True)

    # Merge into existing summary & iteration_curves (replace if already present)
    existing_map = {s["variant"]: s for s in existing["summary"]}
    for lbl, _, _, _, _ in new_variants:
        existing_map[lbl] = {
            "variant": lbl,
            "mean_acc": round(float(np.mean(agg[lbl]["acc"])), 4),
            "mean_bal_acc": round(float(np.mean(agg[lbl]["bal_acc"])), 4),
            "mean_red_pct": round(float(np.mean(agg[lbl]["red"])) * 100.0, 2),
        }
        existing["iteration_curves"][lbl] = [round(float(v), 4) for v in np.mean(iter_agg[lbl], axis=0)]

    order = [
        "HOM", "HOM+NOV", "HOM+GUARD", "HOM-B", "I-ADAPT", "I-CM", "I-LISTEN", "I-LISTEN-B",
        "STD", "STD+NOV", "STD+GUARD", "STD+CM", "STD-B",
        "CD", "CD+NOV", "CD+GUARD", "CD+CM", "CD+LISTEN", "CD+LISTEN-B", "CD-B",
    ]
    existing["summary"] = [existing_map[k] for k in order if k in existing_map]
    existing["generated_at"] = datetime.now().isoformat(timespec="seconds")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    summary = existing["summary"]
    n, it, r = existing["n_datasets"], existing["n_seeds"], existing["fixed_radius"]

    def save_series_plot(title, names, fname, colors, rotate=True, fs=(12.2, 4.5)):
        sub = [s for s in summary if s["variant"] in names]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fs)
        style_dark_ax(ax1, fig); style_dark_ax(ax2, fig)
        xs = [s["variant"] for s in sub]
        ba = [s["mean_bal_acc"] for s in sub]
        rd = [s["mean_red_pct"] for s in sub]
        ax1.bar(xs, ba, color=colors[:len(sub)])
        lo, hi = min(ba), max(ba); pad = max(0.015, (hi - lo) * 0.4)
        ax1.set_ylim(max(0, lo - pad), min(1.02, hi + pad))
        ax1.set_title("Mean Balanced Accuracy")
        for i, v in enumerate(ba):
            ax1.text(i, v + pad * 0.08, f"{v*100:.2f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8, fontweight="bold")
        ax2.bar(xs, rd, color=colors[:len(sub)])
        lo2, hi2 = min(rd), max(rd); pad2 = max(2.0, (hi2 - lo2) * 0.4)
        ax2.set_ylim(max(0, lo2 - pad2), min(105, hi2 + pad2))
        ax2.set_title("Mean Object Reduction (%)")
        for i, v in enumerate(rd):
            ax2.text(i, v + pad2 * 0.08, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8, fontweight="bold")
        if rotate:
            for ax in (ax1, ax2):
                ax.tick_params(axis="x", rotation=28)
                for lbl in ax.get_xticklabels():
                    lbl.set_horizontalalignment("right")
        fig.suptitle(title, color="#f8fafc", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(STATIC_DIR, fname), dpi=130, bbox_inches="tight", facecolor="#0f172a")
        plt.close(fig)

    save_series_plot(f"Series 2: STD vs Interactive & CSG-B (r={r}, {n} datasets, {it} iters)", ["STD", "STD+NOV", "STD+GUARD", "STD+CM", "STD-B"], "ergr_series_std.png", ["#94a3b8", "#38bdf8", "#22c55e", "#fb7185", "#60a5fa"])
    save_series_plot(f"Series 3: CD vs Interactive & CSG-B (r={r}, {n} datasets, {it} iters)", ["CD", "CD+NOV", "CD+GUARD", "CD+CM", "CD+LISTEN", "CD+LISTEN-B", "CD-B"], "ergr_series_cd.png", ["#94a3b8", "#f59e0b", "#22c55e", "#fb7185", "#2dd4bf", "#4ade80", "#60a5fa"], fs=(13.2, 4.6))

    # Collective chart: all 20 variants
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2))
    style_dark_ax(ax1, fig); style_dark_ax(ax2, fig)
    ordered = sorted(summary, key=lambda s: s["mean_bal_acc"], reverse=True)
    xs = [s["variant"] for s in ordered]
    ba = [s["mean_bal_acc"] for s in ordered]
    rd = [s["mean_red_pct"] for s in ordered]
    cols = ["#4ade80" if "-B" in x else ("#22c55e" if "GUARD" in x else ("#fb7185" if "CM" in x else ("#2dd4bf" if "LISTEN" in x else ("#c084fc" if "NOV" in x else "#94a3b8")))) for x in xs]
    ax1.barh(xs[::-1], ba[::-1], color=cols[::-1])
    lo, hi = min(ba), max(ba); pad = max(0.015, (hi - lo) * 0.22)
    ax1.set_xlim(max(0, lo - pad), min(1.02, hi + pad))
    ax1.set_title("All 20 Methods — Mean Balanced Accuracy")
    ax2.barh(xs[::-1], rd[::-1], color=cols[::-1])
    lo2, hi2 = min(rd), max(rd); pad2 = max(2.0, (hi2 - lo2) * 0.22)
    ax2.set_xlim(max(0, lo2 - pad2), min(105, hi2 + pad2))
    ax2.set_title("All 20 Methods — Mean Object Reduction (%)")
    fig.suptitle(f"Collective ERGR Ensemble Study ({n} datasets × {it} iterations)", color="#f8fafc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ergr_collective.png"), dpi=130, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)

    # Regenerate ergr_iterations.png with ALL 20 variants
    ic = existing["iteration_curves"]
    fig_it, ax_it = plt.subplots(figsize=(13.2, 5.6))
    style_dark_ax(ax_it, fig_it)
    pal = {
        "HOM": ("#94a3b8", "--", "o"), "HOM+NOV": ("#c084fc", "-", "^"), "HOM+GUARD": ("#22c55e", "-", "P"),
        "HOM-B": ("#60a5fa", "-", "o"), "I-ADAPT": ("#f59e0b", "-", "D"), "I-CM": ("#fb7185", "-", "s"),
        "I-LISTEN": ("#2dd4bf", "-", "^"), "I-LISTEN-B": ("#4ade80", "-", "v"),
        "STD": ("#64748b", ":", "v"), "STD+NOV": ("#38bdf8", ":", "D"), "STD+GUARD": ("#2dd4bf", ":", "s"),
        "STD+CM": ("#fb7185", ":", "o"), "STD-B": ("#93c5fd", ":", "^"),
        "CD": ("#f59e0b", "--", "o"), "CD+NOV": ("#e879f9", "--", "^"), "CD+GUARD": ("#86efac", "--", "s"),
        "CD+CM": ("#fda4af", "--", "D"), "CD+LISTEN": ("#5eead4", "--", "P"),
        "CD+LISTEN-B": ("#bef264", "--", "v"), "CD-B": ("#fde047", "--", "*"),
    }
    xs_it = list(range(1, it + 1))
    all_c = []
    ordered_keys = sorted(ic.keys(), key=lambda k: ic[k][-1], reverse=True)
    for k in ordered_keys:
        curve = ic[k]
        all_c.extend(curve)
        col, ls, mk = pal.get(k, ("#38bdf8", "-", "o"))
        ax_it.plot(xs_it, curve, linestyle=ls, marker=mk, markevery=7, markersize=5.0,
                   markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.0,
                   linewidth=1.15, color=col, label=f"{k} ({curve[-1]*100:.2f}%)")
    lo_c, hi_c = min(all_c), max(all_c)
    pad_c = max(0.015, (hi_c - lo_c) * 0.12)
    ax_it.set_ylim(max(0, lo_c - pad_c), min(1.02, hi_c + pad_c))
    ax_it.set_xlabel("Committee iteration (number of granule reflections)")
    ax_it.set_ylabel(f"Mean Balanced Accuracy ({n} real datasets)")
    ax_it.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax_it.set_title(f"Iteration-by-Iteration Ensemble Convergence — All {len(ordered_keys)} Variants ({n} real datasets × {it} iters)")
    plt.tight_layout()
    fig_it.savefig(os.path.join(STATIC_DIR, "ergr_iterations.png"), dpi=130, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig_it)

    print("EXTENDED DONE:", len(summary), "variants saved to", OUT_JSON)


if __name__ == "__main__":
    main()
