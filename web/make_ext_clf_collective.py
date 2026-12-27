import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
IN_JSON = os.path.join(STATIC_DIR, "ext_clf_study_results.json")

CLF_STYLE = {
    "SVM (RBF)": ("#38bdf8", "o"),
    "KNN (k=5)": ("#22c55e", "s"),
    "Random Forest": ("#c084fc", "^"),
    "ExtraTrees": ("#06b6d4", "d"),
    "Logistic Regression": ("#f59e0b", "D"),
    "Decision Tree": ("#fb7185", "v"),
    "Gradient Boosting": ("#2dd4bf", "P"),
    "Naive Bayes": ("#94a3b8", "X"),
    "CSG": ("#facc15", "*"),
    "CSG-B": ("#a3e635", "h"),
    "CSG-EPS": ("#f472b6", "p"),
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


def main():
    with open(IN_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    summary = d["summary"]
    clfs = d["classifiers"]
    methods = [r["method"] for r in summary]
    hom_row = next(r for r in summary if r["method"] == "HOM")

    # 1. Collective Heatmap (10 classifiers x 14 methods, Mean Balanced Accuracy %)
    mat = np.array([
        [r["classifiers"][c]["balanced_accuracy"] * 100 for r in summary]
        for c in clfs
    ])
    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    style_dark_ax(ax, fig)
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(clfs)))
    ax.set_yticklabels(clfs, fontsize=9)
    vmin, vmax = mat.min(), mat.max()
    mid = (vmin + vmax) / 2.0
    for i in range(len(clfs)):
        for j in range(len(methods)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.3, fontweight="bold",
                    color="#0f172a" if val > mid + 0.1 * (vmax - vmin) else "#f8fafc")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Mean Balanced Accuracy (%)", color="#e2e8f0")
    cbar.ax.tick_params(colors="#cbd5e1")
    ax.set_title(f"Collective Mean Balanced Accuracy — All {len(clfs)} Classifiers × {len(methods)} Methods ({d['n_datasets']} Real Datasets)")
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_collective.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)

    # 2. Delta Balanced Accuracy vs Base HOM Heatmap
    delta_methods = [m for m in methods if m not in ("Full Data", "HOM")]
    dmat = np.zeros((len(clfs), len(delta_methods)))
    for i, c in enumerate(clfs):
        base = hom_row["classifiers"][c]["balanced_accuracy"] * 100
        for j, m in enumerate(delta_methods):
            row = next(r for r in summary if r["method"] == m)
            dmat[i, j] = row["classifiers"][c]["balanced_accuracy"] * 100 - base
    abs_lim = max(1.0, float(np.percentile(np.abs(dmat), 96)))
    fig, ax = plt.subplots(figsize=(12.8, 5.6))
    style_dark_ax(ax, fig)
    im = ax.imshow(dmat, cmap="RdYlGn", vmin=-abs_lim, vmax=abs_lim, aspect="auto")
    ax.set_xticks(np.arange(len(delta_methods)))
    ax.set_xticklabels(delta_methods, rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(clfs)))
    ax.set_yticklabels(clfs, fontsize=9)
    for i in range(len(clfs)):
        for j in range(len(delta_methods)):
            val = dmat[i, j]
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=7.2, fontweight="bold",
                    color="#0f172a" if abs(val) < abs_lim * 0.65 else "#f8fafc")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Δ Balanced Accuracy vs Base HOM (pp)", color="#e2e8f0")
    cbar.ax.tick_params(colors="#cbd5e1")
    ax.set_title(f"Gain / Loss vs Base HOM (pp) — All {len(clfs)} Classifiers")
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_delta_hom.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)

    # 3. Trade-off scatter (All 10 classifiers)
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    style_dark_ax(ax, fig)
    for c in clfs:
        col, mk = CLF_STYLE.get(c, ("#38bdf8", "o"))
        xs = [r["reduction_pct"] for r in summary]
        ys = [r["classifiers"][c]["balanced_accuracy"] * 100 for r in summary]
        ax.scatter(xs, ys, s=48, marker=mk, facecolors="none", edgecolors=col, linewidths=1.35, label=c)
    ax.set_xlabel("Object Reduction (%)")
    ax.set_ylabel("Mean Balanced Accuracy (%)")
    ax.set_title(f"Balanced Accuracy vs Object Reduction — All {len(clfs)} Classifiers")
    ax.grid(True, linestyle="--", alpha=0.22, color="#64748b")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.2, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, "ext_clf_tradeoff.png"), dpi=130, facecolor="#0f172a")
    plt.close(fig)
    print("Regenerated all 3 collective charts for all 10 classifiers.")


if __name__ == "__main__":
    main()
