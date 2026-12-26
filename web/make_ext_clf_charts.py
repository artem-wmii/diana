import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
IN_JSON = os.path.join(STATIC_DIR, "ext_clf_study_results.json")

CLF_META = [
    ("SVM (RBF)", "ext_clf_svm.png", "#38bdf8"),
    ("KNN (k=5)", "ext_clf_knn.png", "#22c55e"),
    ("Random Forest", "ext_clf_rf.png", "#c084fc"),
]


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
    with open(IN_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    summary = d["summary"]
    labels = [r["method"] for r in summary]
    x = np.arange(len(labels))
    hom_row = next(r for r in summary if r["method"] == "HOM")

    for clf_name, out_png, col in CLF_META:
        bal = [r["classifiers"][clf_name]["balanced_accuracy"] * 100 for r in summary]
        acc = [r["classifiers"][clf_name]["accuracy"] * 100 for r in summary]
        red = [r["reduction_pct"] for r in summary]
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

        fig.suptitle(f"{clf_name} on Interactive Granules ({d['n_datasets']} Real Datasets × {d['n_seeds']} Seeds)", color="#f8fafc", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(STATIC_DIR, out_png), dpi=130, facecolor="#0f172a")
        plt.close(fig)
        print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
