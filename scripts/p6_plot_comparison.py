# scripts/p6_plot_comparison.py
"""
Report figures: professor's baseline MLP vs my final model (5-fold video CV).

    python scripts/p6_plot_comparison.py

Reads results/cv_results.csv and results/<exp>_cv_confusion.npy (written by
p3_2_train_my_model.py --cv) and saves:
  results/fig1_baseline_vs_mine.png     accuracy + per-class recall
  results/fig2_experiments.png          every experiment in order
  results/fig3_confusion_compare.png    confusion matrices side by side
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

BASELINE = "exp0_baseline"     # professor position-only MLP
MINE = "exp14_upper60"        # compact upper-body temporal CNN, 2-second windows
EXP_LABELS = [
    ("exp0_baseline", "Professor baseline MLP", "base"),
    ("exp4_rot", "Rotated full-pose MLP", "other"),
    ("exp10_upper_cnn", "Upper-body CNN, 1s", "other"),
    ("exp11_upper_gru", "Upper-body GRU", "other"),
    ("exp12_upper30_std", "Upper-body CNN, 1s + standardized", "other"),
    ("exp13_upper60_std", "Upper-body CNN, 2s + standardized", "other"),
    ("exp14_upper60", "Ours: upper-body CNN, 2s", "mine"),
    ("exp15_upper90", "Upper-body CNN, 3s", "other"),
]

# reference palette (dataviz skill): slot 1 blue, slot 2 orange, light surface inks
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c2c2c2"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "figure.facecolor": "white", "axes.facecolor": "white",
})


def load_rows():
    rows = {}
    with open(RES / "cv_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["exp"]] = r          # last run of each experiment wins
    return rows


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def video_metrics(exp, n_classes):
    """Aggregate each out-of-fold video's window probabilities before scoring."""
    data = np.load(RES / f"{exp}_cv_probs.npz")
    probs, truth, videos = data["probs"], data["y"], data["video"]
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for video in np.unique(videos):
        mask = videos == video
        true_label = int(truth[mask][0])
        pred_label = int(probs[mask].mean(axis=0).argmax())
        cm[true_label, pred_label] += 1
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    return float(np.trace(cm) / max(cm.sum(), 1)), recall, cm


def fig1(rows, names):
    cats = ["Overall accuracy"] + names
    base_acc, base_recall, _ = video_metrics(BASELINE, len(names))
    mine_acc, mine_recall, _ = video_metrics(MINE, len(names))
    baseline = [base_acc] + list(base_recall)
    mine = [mine_acc] + list(mine_recall)
    x, width = np.arange(len(cats)), 0.36

    fig, ax = plt.subplots(figsize=(10, 4.4))
    style(ax)
    for vals, offset, color, label in [
        (baseline, -width / 2, BLUE, "Professor baseline MLP"),
        (mine, width / 2, ORANGE, "Ours: upper-body temporal CNN"),
    ]:
        bars = ax.bar(x + offset, vals, width, color=color, edgecolor="white", linewidth=2, label=label)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(0.25, color=INK2, linewidth=1, linestyle=(0, (4, 3)), label="Chance (4 classes)")
    ax.axvline(0.5, color=GRID, linewidth=1)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy / class recall")
    ax.set_title("Professor baseline vs our model: 5-fold CV, probabilities averaged per video",
                 fontsize=11, loc="left", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.76, 1))
    fig.savefig(RES / "fig1_baseline_vs_mine.png", dpi=200)
    plt.close(fig)


def fig2(rows):
    items = [(exp, label, group) for exp, label, group in EXP_LABELS if exp in rows]
    y = np.arange(len(items))[::-1]
    color = {"base": BLUE, "mine": ORANGE, "other": GRAY}

    fig, ax = plt.subplots(figsize=(9, max(4.6, 0.58 * len(items))))
    style(ax, grid_axis="x")
    for yi, (exp, label, group) in zip(y, items):
        acc, mean, std = (float(rows[exp][key]) for key in ("cv_acc", "fold_mean", "fold_std"))
        ax.barh(yi, acc, height=0.62, color=color[group], edgecolor="white", linewidth=2)
        ax.plot([mean - std, mean + std], [yi, yi], color=INK, linewidth=1.2)
        ax.text(max(acc, mean + std) + 0.015, yi, f"{acc:.3f}", va="center", fontsize=9,
                color=INK, fontweight="bold" if group == "mine" else "normal")
    ax.axvline(float(rows[BASELINE]["cv_acc"]), color=BLUE, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(y, [label for _, label, _ in items])
    ax.set_xlim(0, max(float(rows[exp]["cv_acc"]) for exp, _, _ in items) + 0.12)
    ax.set_xlabel("Window-level 5-fold CV accuracy (line: fold mean ? standard deviation)")
    ax.set_title("Model experiments", fontsize=11, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(RES / "fig2_experiments.png", dpi=200)
    plt.close(fig)


def fig3(names):
    cmap = LinearSegmentedColormap.from_list("blue_seq", SEQ)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, (exp, title) in zip(axes, [
        (BASELINE, "Professor baseline MLP"),
        (MINE, "Upper-body temporal CNN"),
    ]):
        _, _, cm = video_metrics(exp, len(names))
        rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if rate[i, j] > 0.55 else INK)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{title} (accuracy {acc:.3f}, {np.trace(cm)}/{cm.sum()})", fontsize=10, color=INK)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True", rotation=0, labelpad=14, va="center")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Video-level confusion matrices (5-fold video-grouped CV)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "fig3_confusion_compare.png", dpi=200)
    plt.close(fig)


def main():
    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    rows = load_rows()
    fig1(rows, names)
    fig2(rows)
    fig3(names)
    print("Saved:", *(RES / n for n in ["fig1_baseline_vs_mine.png", "fig2_experiments.png",
                                        "fig3_confusion_compare.png"]), sep="\n  ")


if __name__ == "__main__":
    main()
