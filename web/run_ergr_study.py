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
MAX_ROWS = 320  # cap very large datasets so all finish cleanly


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


def reflect_interactive(env, base_mode, i_mode, seed, r=None):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(env.n)
    covered = np.zeros(env.n, bool)
    zz, yy, qq = [], [], []
    fixed = env.fixed(base_mode, r) if base_mode in ("STD", "CD") else None
    for i in perm:
        g = fixed[i] if fixed is not None else env.hom[i]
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
        diff = np.abs(env.x[fresh] - z)
        q = (diff <= np.float32(cgran.EPS)).mean(0).astype(np.float32)
        zz.append(z); yy.append(label); qq.append(q)
        covered[g] = True
        if covered.all():
            break
    return cgran.Reflection(cgran.arr(zz), np.asarray(yy, dtype=int), np.zeros(len(zz), dtype=int), cgran.arr(qq), {"n_proto": len(zz), "reduction": 1.0 - len(zz) / max(1, env.n)}, [])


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
    synth_skip = {"data0.csv", "data5.csv", "data10.csv", "data25.csv", "data50.csv"}
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        csv_names = sorted(n for n in z.namelist() if n.lower().endswith(".csv") and os.path.basename(n) not in synth_skip)

    variants = [
        ("HOM", "HOM", "NONE", None, False),
        ("HOM+NOV", "HOM", "NOV", None, False),
        ("HOM+GUARD", "HOM", "GUARD", None, False),
        ("HOM-B", "HOM", "NONE", None, True),
        ("I-ADAPT", "I-ADAPT", "NEW", None, False),
        ("I-CM", "I-CM", "NEW", None, False),
        ("I-LISTEN", "I-LISTEN", "NEW", None, False),
        ("I-LISTEN-B", "I-LISTEN", "NEW", None, True),
        ("STD", "STD", "NONE", FIXED_R, False),
        ("STD+NOV", "STD", "NOV", FIXED_R, False),
        ("STD+GUARD", "STD", "GUARD", FIXED_R, False),
        ("CD", "CD", "NONE", FIXED_R, False),
        ("CD+NOV", "CD", "NOV", FIXED_R, False),
        ("CD+GUARD", "CD", "GUARD", FIXED_R, False),
    ]

    per_dataset = []
    agg = {lbl: {"acc": [], "bal_acc": [], "red": []} for lbl, _, _, _, _ in variants}
    iter_agg = {lbl: [] for lbl, _, _, _, _ in variants}

    for idx, fname in enumerate(csv_names, 1):
        path = os.path.join(DATA_DIR, os.path.basename(fname))
        if not os.path.isfile(path):
            continue
        parsed = load_csv_xy(path)
        if parsed is None:
            continue
        X, y, k = parsed
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
            X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
            env = cgran_inter.Interactive(X_tr_sc, y_tr, k)
            ds_res = {"dataset": os.path.basename(fname), "rows": int(len(X)), "features": int(X.shape[1]), "classes": int(k), "variants": {}}
            for lbl, bm, im, rv, use_bal in variants:
                P_list, reds = [], []
                for s in SEEDS:
                    if im == "NEW":
                        R = env.reflect_new(bm, s, shared=True)
                    else:
                        R = reflect_interactive(env, bm, im, s, r=rv)
                    if use_bal:
                        nei = cgran.neighbors(X_te_sc, R, memory=True)
                        P_list.append(cgran_inter.balanced_support(nei, R.labels, k))
                    else:
                        P_list.append(cgran.predict(X_te_sc, R, k, memory=True))
                    reds.append(R.measures["reduction"])
                P = np.asarray(P_list)
                # Cumulative mean probability curve for every iteration t = 1..N_SEEDS
                cum_p = np.cumsum(P, axis=0) / np.arange(1, N_SEEDS + 1)[:, None, None]
                curve_bal = [float(balanced_accuracy_score(y_te, cum_p[t].argmax(1))) for t in range(N_SEEDS)]
                iter_agg[lbl].append(curve_bal)
                preds = cum_p[-1].argmax(1)
                acc = float(accuracy_score(y_te, preds))
                bal = float(curve_bal[-1])
                red = float(np.mean(reds))
                agg[lbl]["acc"].append(acc)
                agg[lbl]["bal_acc"].append(bal)
                agg[lbl]["red"].append(red)
                ds_res["variants"][lbl] = {"acc": round(acc, 4), "bal_acc": round(bal, 4), "red": round(red, 4)}
            per_dataset.append(ds_res)
            print(f"[{idx}/{len(csv_names)}] {fname} OK", flush=True)
        except Exception as e:
            print(f"[{idx}/{len(csv_names)}] {fname} SKIP: {e}", flush=True)

    summary = []
    for lbl, _, _, _, _ in variants:
        summary.append({
            "variant": lbl,
            "mean_acc": round(float(np.mean(agg[lbl]["acc"])), 4),
            "mean_bal_acc": round(float(np.mean(agg[lbl]["bal_acc"])), 4),
            "mean_red_pct": round(float(np.mean(agg[lbl]["red"])) * 100.0, 2),
        })

    # Plot 3 series + collective chart
    def save_series_plot(title, names, fname, colors):
        sub = [s for s in summary if s["variant"] in names]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        style_dark_ax(ax1, fig); style_dark_ax(ax2, fig)
        xs = [s["variant"] for s in sub]
        ba = [s["mean_bal_acc"] for s in sub]
        rd = [s["mean_red_pct"] for s in sub]
        ax1.bar(xs, ba, color=colors)
        lo, hi = min(ba), max(ba)
        pad = max(0.015, (hi - lo) * 0.4)
        ax1.set_ylim(max(0, lo - pad), min(1.02, hi + pad))
        ax1.set_title("Mean Balanced Accuracy")
        for i, v in enumerate(ba):
            ax1.text(i, v + pad * 0.08, f"{v*100:.2f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
        ax2.bar(xs, rd, color=colors)
        lo2, hi2 = min(rd), max(rd)
        pad2 = max(2.0, (hi2 - lo2) * 0.4)
        ax2.set_ylim(max(0, lo2 - pad2), min(105, hi2 + pad2))
        ax2.set_title("Mean Object Reduction (%)")
        for i, v in enumerate(rd):
            ax2.text(i, v + pad2 * 0.08, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
        fig.suptitle(title, color="#f8fafc", fontsize=12, fontweight="bold")
        out = os.path.join(STATIC_DIR, fname)
        fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="#0f172a")
        plt.close(fig)

    save_series_plot(f"Series 1: HOM vs Interactive & New ({len(per_dataset)} datasets, {N_SEEDS} iters)", ["HOM", "HOM+NOV", "HOM+GUARD", "HOM-B", "I-ADAPT", "I-CM", "I-LISTEN", "I-LISTEN-B"], "ergr_series_hom.png", ["#94a3b8", "#c084fc", "#22c55e", "#38bdf8", "#f59e0b", "#fb7185", "#2dd4bf", "#4ade80"])
    save_series_plot(f"Series 2: STD vs Interactive (r={FIXED_R}, {len(per_dataset)} datasets, {N_SEEDS} iters)", ["STD", "STD+NOV", "STD+GUARD"], "ergr_series_std.png", ["#94a3b8", "#38bdf8", "#22c55e"])
    save_series_plot(f"Series 3: CD vs Interactive (r={FIXED_R}, {len(per_dataset)} datasets, {N_SEEDS} iters)", ["CD", "CD+NOV", "CD+GUARD"], "ergr_series_cd.png", ["#94a3b8", "#f59e0b", "#22c55e"])

    # Collective chart: all 9 variants together
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    style_dark_ax(ax1, fig); style_dark_ax(ax2, fig)
    ordered = sorted(summary, key=lambda s: s["mean_bal_acc"], reverse=True)
    xs = [s["variant"] for s in ordered]
    ba = [s["mean_bal_acc"] for s in ordered]
    rd = [s["mean_red_pct"] for s in ordered]
    cols = ["#22c55e" if "GUARD" in x else ("#c084fc" if "NOV" in x else "#94a3b8") for x in xs]
    ax1.barh(xs[::-1], ba[::-1], color=cols[::-1])
    lo, hi = min(ba), max(ba)
    pad = max(0.015, (hi - lo) * 0.25)
    ax1.set_xlim(max(0, lo - pad), min(1.02, hi + pad))
    ax1.set_title("All Methods — Mean Balanced Accuracy")
    ax2.barh(xs[::-1], rd[::-1], color=cols[::-1])
    lo2, hi2 = min(rd), max(rd)
    pad2 = max(2.0, (hi2 - lo2) * 0.25)
    ax2.set_xlim(max(0, lo2 - pad2), min(105, hi2 + pad2))
    ax2.set_title("All Methods — Mean Object Reduction (%)")
    fig.suptitle(f"Collective ERGR Ensemble Study ({len(per_dataset)} datasets × {N_SEEDS} iterations)", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(STATIC_DIR, "ergr_collective.png"), dpi=130, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)

    # Iteration-by-iteration collective chart across all 40 datasets
    iteration_curves = {}
    fig_it, ax_it = plt.subplots(figsize=(12.2, 4.8))
    style_dark_ax(ax_it, fig_it)
    xs_it = list(range(1, N_SEEDS + 1))
    pal = {
        "HOM": ("#94a3b8", "--", "o"),
        "HOM+NOV": ("#c084fc", "-", "^"),
        "HOM+GUARD": ("#22c55e", "-", "P"),
        "HOM-B": ("#60a5fa", "-", "o"),
        "I-ADAPT": ("#f59e0b", "-", "D"),
        "I-CM": ("#fb7185", "-", "s"),
        "I-LISTEN": ("#2dd4bf", "-", "^"),
        "I-LISTEN-B": ("#4ade80", "-", "v"),
        "STD": ("#64748b", ":", "v"),
        "STD+NOV": ("#38bdf8", "-", "D"),
        "STD+GUARD": ("#2dd4bf", "--", "s"),
        "CD": ("#f59e0b", "--", "o"),
        "CD+NOV": ("#fb7185", "--", "^"),
        "CD+GUARD": ("#86efac", "--", "s"),
    }
    all_c = []
    for lbl, _, _, _, _ in variants:
        mean_curve = np.mean(iter_agg[lbl], axis=0)
        iteration_curves[lbl] = [round(float(v), 4) for v in mean_curve]
        all_c.extend(iteration_curves[lbl])
        col, ls, mk = pal[lbl]
        ax_it.plot(
            xs_it, iteration_curves[lbl],
            linestyle=ls, marker=mk, markevery=6, markersize=5.0,
            markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.05,
            linewidth=1.15, color=col,
            label=f"{lbl} (final {iteration_curves[lbl][-1]*100:.2f}%)"
        )
    lo_c, hi_c = min(all_c), max(all_c)
    pad_c = max(0.015, (hi_c - lo_c) * 0.15)
    ax_it.set_ylim(max(0, lo_c - pad_c), min(1.02, hi_c + pad_c))
    ax_it.set_xlabel("Committee iteration (number of granule reflections)")
    ax_it.set_ylabel("Mean Balanced Accuracy (40 datasets)")
    ax_it.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_it.set_title(f"Iteration-by-Iteration Ensemble Convergence ({len(per_dataset)} datasets × {N_SEEDS} iters)")
    fig_it.savefig(os.path.join(STATIC_DIR, "ergr_iterations.png"), dpi=130, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig_it)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_datasets": len(per_dataset),
        "n_seeds": N_SEEDS,
        "fixed_radius": FIXED_R,
        "max_rows_cap": MAX_ROWS,
        "summary": summary,
        "iteration_curves": iteration_curves,
        "per_dataset": per_dataset,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"DONE: {len(per_dataset)} datasets saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
