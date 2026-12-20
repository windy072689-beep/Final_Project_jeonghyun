# scripts/p7_tradeoff.py
"""
Project-goal view of the CV results: the creature should react to interactions
(greet/pet/reach) and NOT react to daily actions.

  false-trigger rate  = daily windows predicted as an interaction   (lower is better)
  interaction recall  = interaction windows predicted as the right interaction (higher is better)

Also sweeps a confidence threshold on the final model (exp8): react only if the
top interaction probability >= tau, otherwise treat the window as daily.

    python scripts/p7_tradeoff.py      -> results/fig4_tradeoff.png, results/tradeoff.csv
Needs results/<exp>_cv_probs.npz from p3_2_train_my_model.py --cv.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DAILY = 0
MODELS = [  # (exp, label, color, label offset in points, vertical alignment)
    ("exp3_rotfix", "교수님 MLP (실험 3)", "#257de0", (-10, -8), "top"),
    ("exp4_rot", "실험 4: 몸 방향 정규화", "#00b894", (-10, 10), "bottom"),
    ("exp5_rot_mirror", "실험 5: + 좌우 반전", "#f47230", (-12, 12), "bottom"),
    ("exp9_dailyw3", "실험 9:\n5 + daily 가중치 3", "#6a4ce2", (10, 6), "bottom"),
]
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": AXIS})


def rates(pred, y):
    d, i = y == DAILY, y != DAILY
    return float((pred[d] != DAILY).mean()), float((pred[i] == y[i]).mean()), float((pred == y).mean())


def threshold_pred(p, tau):
    inter = p[:, 1:]
    return np.where(inter.max(1) >= tau, 1 + inter.argmax(1), DAILY)


def main():
    rows, pts = [], {}
    for exp, *_ in MODELS:
        d = np.load(RES / f"{exp}_cv_probs.npz")
        p, y = d["probs"], d["y"]
        ft, ir, acc = rates(p.argmax(1), y)
        pts[exp] = (ft, ir)
        rows.append([exp, "argmax", round(ft, 3), round(ir, 3), round(acc, 3)])
        if exp == "exp5_rot_mirror":
            curve = [rates(threshold_pred(p, t), y) for t in TAUS]
            for t, (cft, cir, cacc) in zip(TAUS, curve):
                rows.append(["exp8_threshold", f"tau={t}", round(cft, 3), round(cir, 3), round(cacc, 3)])

    with open(RES / "tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["exp", "rule", "false_trigger_rate", "interaction_recall", "accuracy"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.2, 5))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    cx = [c[0] for c in curve]
    cy = [c[1] for c in curve]
    ax.plot([pts["exp5_rot_mirror"][0]] + cx, [pts["exp5_rot_mirror"][1]] + cy, color="#f47230",
            linewidth=2, linestyle=(0, (4, 3)), zorder=2)
    ax.scatter(cx, cy, s=28, color="white", edgecolor="#f47230", linewidth=1.5, zorder=3)
    for t, x, y in zip(TAUS, cx, cy):
        if t in (0.8, 0.95):
            ax.annotate(f"τ={t}", (x, y), xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.text(0.205, 0.17, "실험 8: 실험 5 + 확신도 임계값 τ\n(τ를 올릴수록 덜 반응)", fontsize=8.5, color=INK2)

    for exp, label, color, offset, va in MODELS:
        x, y = pts[exp]
        ax.scatter([x], [y], s=110, color=color, edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(f"{label}\n오반응 {x:.2f} · 교감 {y:.2f}", (x, y), xytext=offset, ha="left" if offset[0] > 0 else "right",
                    textcoords="offset points", fontsize=8.5, color=INK, va=va)

    ax.set_xlim(-0.01, 0.3)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("오반응률: daily를 교감 행동으로 착각한 비율  (낮을수록 좋음 ←)")
    ax.set_ylabel("교감 행동 인식률 (greet/pet/reach 재현율)  (높을수록 좋음 ↑)")
    ax.set_title("프로젝트 목적 기준 비교 — 왼쪽 위가 좋음 (5-fold 교차검증)", fontsize=11, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(RES / "fig4_tradeoff.png", dpi=200)
    plt.close(fig)
    for r in rows:
        print(*r, sep="\t")
    print("Saved", RES / "fig4_tradeoff.png")


if __name__ == "__main__":
    main()
