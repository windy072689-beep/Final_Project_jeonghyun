# scripts/p5_evaluate.py
"""
Evaluate the trained model on the validation split and on the test videos.

    python scripts/p5_evaluate.py                 # val + test, tag "baseline"
    python scripts/p5_evaluate.py --tag exp1      # name the run (output file prefix)
    python scripts/p5_evaluate.py --exp exp4_vel  # evaluate my model checkpoints/exp4_vel.pth

Reports two levels:
  - window level: every 30-frame window is one prediction
  - video level : window probabilities averaged per video (what p4 shows)

Outputs (results/):
  <tag>_confusion_<split>.png   confusion matrix (video level for test, window level for val)
  <tag>_test_videos.csv         per-video prediction, confidence, correct or not
  experiments.csv               one row per run, appended
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import (SEED, create_sequences, load_raw_keypoints,
                               split_video_paths)  # noqa: E402
from p3_train_mlp import ActionMLP  # noqa: E402
from my_models import (apply_feature_scaler, apply_motion_override, build_model,
                       make_features)  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
TEST_DIR = ROOT / "data" / "test_keypoints"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
OUT_DIR = ROOT / "results"


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def most_confused(cm, names):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    if off.max() == 0:
        return "none"
    i, j = np.unravel_index(off.argmax(), off.shape)
    return f"{names[i]} -> {names[j]} ({off[i, j]})"


def predict(model, X, device):
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def load_validation_sequences(labels, seq_len, stride):
    """Recreate p2's video-level validation split for any configured window length."""
    rng = np.random.default_rng(SEED)
    X_val, y_val = [], []
    for class_name, label in sorted(labels.items(), key=lambda item: item[1]):
        paths = sorted((ROOT / "data" / "raw_keypoints" / class_name).glob("*.npz"))
        _, val_paths = split_video_paths(paths, rng)
        for path in val_paths:
            windows = create_sequences(load_raw_keypoints(path), seq_length=seq_len, stride=stride)
            X_val.extend(windows)
            y_val.extend([label] * len(windows))
    if not X_val:
        raise RuntimeError(f"No validation windows for seq_len={seq_len}, stride={stride}")
    return np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None, help="run name for the output files")
    parser.add_argument("--exp", default=None,
                        help="my model from p3_2 (checkpoints/<exp>.pth + .json); default: baseline MLP")
    args = parser.parse_args()
    args.tag = args.tag or args.exp or "baseline"

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    n = len(names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.exp:
        with open(ROOT / "checkpoints" / f"{args.exp}.json", encoding="utf-8") as f:
            cfg = json.load(f)
        features = cfg["features"]
        seq_len = int(cfg.get("seq_len", 30))
        stride = int(cfg.get("stride", 15))
        model = build_model(cfg["model"], cfg["seq_len"], cfg["in_channels"], n).to(device)
        model_path = ROOT / "checkpoints" / f"{args.exp}.pth"
        feature_mean, feature_std = cfg.get("feature_mean"), cfg.get("feature_std")
        motion_override = bool(cfg.get("motion_override", False))
        motion_threshold = float(cfg.get("motion_threshold", 0.3))
        X_val, y_val = load_validation_sequences(labels, seq_len, stride)
    else:
        X_val = np.load(DATA_DIR / "X_val.npy")
        y_val = np.load(DATA_DIR / "y_val.npy")
        features = "pos"
        seq_len, stride = 30, 15
        feature_mean = feature_std = None
        motion_override, motion_threshold = False, 0.3
        model = ActionMLP(input_size=X_val.shape[1] * X_val.shape[2], num_classes=n).to(device)
        model_path = MODEL_PATH
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    X_val = make_features(X_val, features)
    X_val_motion = X_val.copy()
    if feature_mean is not None and feature_std is not None:
        X_val = apply_feature_scaler(X_val, feature_mean, feature_std)
    model.eval()
    OUT_DIR.mkdir(exist_ok=True)

    # ---- validation (window level) ----
    val_probs = predict(model, X_val, device)
    if motion_override:
        val_probs = apply_motion_override(val_probs, X_val_motion, labels["pet"], labels["reach"],
                                          threshold=motion_threshold)
    val_pred = val_probs.argmax(1)
    val_acc = float((val_pred == y_val).mean())
    cm_val = confusion(y_val, val_pred, n)
    plot_confusion(cm_val, names, f"Val windows ({args.tag}) acc={val_acc:.2f}",
                   OUT_DIR / f"{args.tag}_confusion_val.png")
    print(f"[val]  window acc = {val_acc:.3f}  ({(val_pred == y_val).sum()}/{len(y_val)})")
    print(f"       most confused: {most_confused(cm_val, names)}")

    # ---- test (window + video level) ----
    rows, win_true, win_pred, vid_true, vid_pred = [], [], [], [], []
    for path in sorted(TEST_DIR.glob("*/*.npz")):
        cls = path.parent.name
        if cls not in labels:
            print(f"  skip {path.name}: unknown class folder '{cls}'")
            continue
        seqs = create_sequences(load_raw_keypoints(path), seq_length=seq_len, stride=stride)
        if not seqs:
            print(f"  skip {path.name}: shorter than one window")
            continue
        X_test = make_features(np.asarray(seqs, dtype=np.float32), features)
        X_test_motion = X_test.copy()
        if feature_mean is not None and feature_std is not None:
            X_test = apply_feature_scaler(X_test, feature_mean, feature_std)
        probs = predict(model, X_test, device)
        if motion_override:
            probs = apply_motion_override(probs, X_test_motion, labels["pet"], labels["reach"],
                                          threshold=motion_threshold)
        t = labels[cls]
        win_true += [t] * len(probs)
        win_pred += list(probs.argmax(1))
        avg = probs.mean(0)
        p = int(avg.argmax())
        vid_true.append(t)
        vid_pred.append(p)
        rows.append({"video": f"{cls}/{path.name}", "true": cls, "pred": names[p],
                     "confidence": round(float(avg[p]), 3), "correct": p == t,
                     "windows": len(probs),
                     "window_acc": round(float((probs.argmax(1) == t).mean()), 3)})

    test_win_acc = test_vid_acc = None
    if rows:
        win_true, win_pred = np.array(win_true), np.array(win_pred)
        test_win_acc = float((win_true == win_pred).mean())
        test_vid_acc = float(np.mean(np.array(vid_true) == np.array(vid_pred)))
        cm_test = confusion(vid_true, vid_pred, n)
        plot_confusion(cm_test, names, f"Test videos ({args.tag}) acc={test_vid_acc:.2f}",
                       OUT_DIR / f"{args.tag}_confusion_test.png")
        cm_test_win = confusion(win_true, win_pred, n)
        with open(OUT_DIR / f"{args.tag}_test_videos.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[test] window acc = {test_win_acc:.3f} | video acc = {test_vid_acc:.3f} "
              f"({sum(r['correct'] for r in rows)}/{len(rows)} videos)")
        print(f"       most confused (windows): {most_confused(cm_test_win, names)}")
        for r in rows:
            mark = "OK " if r["correct"] else "XX "
            print(f"  {mark}{r['video']:<40} -> {r['pred']:<6} conf={r['confidence']:.2f} "
                  f"window_acc={r['window_acc']:.2f}")
    else:
        print(f"[test] no test keypoints in {TEST_DIR} - run p1 with test videos first")

    # ---- experiment log ----
    log = OUT_DIR / "experiments.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "val_window_acc", "test_window_acc", "test_video_acc",
                        "n_train_windows", "n_val_windows"])
        X_train_n = len(np.load(DATA_DIR / "y_train.npy"))
        fmt = lambda v: "" if v is None else round(v, 3)
        w.writerow([datetime.now().strftime("%m-%d %H:%M"), args.tag, round(val_acc, 3),
                    fmt(test_win_acc), fmt(test_vid_acc), X_train_n, len(y_val)])
    print(f"\nSaved figures/CSV to {OUT_DIR}")


if __name__ == "__main__":
    main()
