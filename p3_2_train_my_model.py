# scripts/p3_2_train_my_model.py
"""
Train one experiment configuration with exactly the baseline's training setup
(seed 42, Adam lr 1e-3, batch 16, 30 epochs, keep best val acc), changing only
--features and/or --model.

    # single split from p2 (data/dataset), saves checkpoints/<exp>.pth + .json
    python scripts/p3_2_train_my_model.py --exp exp1_vel --features pos_vel --model mlp

    # 5-fold video-level cross-validation (each video is validation exactly once)
    python scripts/p3_2_train_my_model.py --exp exp1_vel --features pos_vel --model mlp --cv

CV reports the best validation checkpoint of every fold, pooled over all 5
folds -> results/cv_results.csv and
results/<exp>_cv_confusion.png.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from my_models import (apply_feature_scaler, build_model, count_params, fit_feature_scaler,
                       apply_motion_override, make_features, mirror)  # noqa: E402
from p2_create_dataset import create_sequences, load_raw_keypoints, SEED  # noqa: E402
from p5_evaluate import confusion, most_confused, plot_confusion  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
MODEL_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
N_FOLDS = 5


def train(Xtr, ytr, Xva, yva, model_name, num_classes, verbose=False, daily_weight=1.0,
          balanced_loss=False, weight_decay=0.0):
    """Same loop as p3_train_mlp.py. Returns best state, best/last val acc, last-epoch val preds."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                              batch_size=BATCH_SIZE, shuffle=True)
    Xva_t = torch.tensor(Xva, device=device)
    model = build_model(model_name, Xtr.shape[1], Xtr.shape[2], num_classes).to(device)
    if balanced_loss:
        counts = np.bincount(ytr, minlength=num_classes)
        weight = len(ytr) / (num_classes * np.maximum(counts, 1))
        weight = torch.tensor(weight, dtype=torch.float32, device=device)
    else:
        weight = torch.ones(num_classes, device=device)
    weight[0] *= daily_weight                    # label 0 = daily (alphabetical)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)

    best_acc, best_epoch, best_state = -1.0, 0, None
    best_preds, best_probs = None, None
    epochs_without_improvement = 0
    patience = 8
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = tr_correct = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_correct += (logits.argmax(1) == y).sum().item()

        model.eval()
        with torch.no_grad():
            logits = model(Xva_t)
            va_loss = criterion(logits, torch.tensor(yva, device=device)).item()
            probs = torch.softmax(logits, 1).cpu().numpy()
            preds = probs.argmax(1)
        va_acc = float((preds == yva).mean())
        history.append((epoch, tr_loss / len(ytr), tr_correct / len(ytr), va_loss, va_acc))
        if verbose:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {tr_loss / len(ytr):.4f} | "
                  f"Train Acc: {tr_correct / len(ytr):.3f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.3f}")
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_preds, best_probs = preds.copy(), probs.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"Early stop: no validation improvement for {patience} epochs.")
                break

    return {"model": model, "best_state": best_state, "best_acc": best_acc, "best_epoch": best_epoch,
            "last_acc": va_acc, "last_preds": preds, "last_probs": probs,
            "best_preds": best_preds, "best_probs": best_probs, "history": history}


def augment(X, y, use_mirror):
    """Training-set only: add left-right mirrored copies."""
    if not use_mirror:
        return X, y
    return np.concatenate([X, mirror(X)]), np.concatenate([y, y])


def load_videos(labels, seq_len=30, stride=15):
    """{class: [(video_name, windows (n,30,99)), ...]} from data/raw_keypoints."""
    videos = {}
    for cls in labels:
        items = []
        for path in sorted((KEYPOINT_DIR / cls).glob("*.npz")):
            seqs = create_sequences(load_raw_keypoints(path), seq_length=seq_len, stride=stride)
            if seqs:
                items.append((path.stem, np.asarray(seqs, dtype=np.float32)))
        videos[cls] = items
    return videos


def run_cv(args, labels):
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    videos = load_videos(labels, seq_len=args.seq_len, stride=args.stride)
    rng = np.random.default_rng(SEED)
    folds = {cls: rng.permutation(len(v)) % N_FOLDS for cls, v in videos.items()}

    all_true, all_pred, fold_rows, all_probs, all_videos = [], [], [], [], []
    for k in range(N_FOLDS):
        Xtr, ytr, Xva, yva, val_names = [], [], [], [], []
        for cls, items in videos.items():
            for (name, win), f in zip(items, folds[cls]):
                if f == k:
                    Xva.append(win); yva += [labels[cls]] * len(win); val_names.append(name)
                    all_videos += [name] * len(win)
                else:
                    Xtr.append(win); ytr += [labels[cls]] * len(win)
        ytr, yva = np.array(ytr, dtype=np.int64), np.array(yva, dtype=np.int64)
        Xtr, ytr = augment(np.concatenate(Xtr), ytr, args.mirror)
        Xtr = make_features(Xtr, args.features)
        Xva = make_features(np.concatenate(Xva), args.features)
        Xva_motion = Xva.copy()
        if args.standardize:
            mean, std = fit_feature_scaler(Xtr)
            Xtr = apply_feature_scaler(Xtr, mean, std)
            Xva = apply_feature_scaler(Xva, mean, std)
        r = train(Xtr, ytr, Xva, yva, args.model, len(labels), daily_weight=args.daily_weight,
                  balanced_loss=args.balanced_loss, weight_decay=args.weight_decay)
        fold_probs = r["best_probs"]
        if args.motion_override:
            fold_probs = apply_motion_override(fold_probs, Xva_motion, labels["pet"], labels["reach"],
                                               threshold=args.motion_threshold)
        fold_preds = fold_probs.argmax(axis=1)
        fold_acc = float((fold_preds == yva).mean())
        all_true += list(yva); all_pred += list(fold_preds); all_probs.append(fold_probs)
        fold_rows.append(fold_acc)
        print(f"  fold {k + 1}: val={', '.join(val_names):<55} "
              f"best checkpoint acc={fold_acc:.3f} @ep{r['best_epoch']}")

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    acc = float((all_true == all_pred).mean())
    cm = confusion(all_true, all_pred, len(names))
    per_class = {n: float(cm[i, i] / max(cm[i].sum(), 1)) for i, n in enumerate(names)}
    OUT_DIR.mkdir(exist_ok=True)
    plot_confusion(cm, names, f"5-fold CV ({args.exp}) acc={acc:.2f}", OUT_DIR / f"{args.exp}_cv_confusion.png")
    np.save(OUT_DIR / f"{args.exp}_cv_confusion.npy", cm)
    np.savez(OUT_DIR / f"{args.exp}_cv_probs.npz", probs=np.concatenate(all_probs),
             y=all_true, video=np.array(all_videos), names=np.array(names))

    print(f"\n[{args.exp}] 5-fold CV pooled acc = {acc:.3f} ({(all_true == all_pred).sum()}/{len(all_true)} windows)"
          f" | fold mean {np.mean(fold_rows):.3f} ± {np.std(fold_rows):.3f}")
    print("  per-class recall: " + ", ".join(f"{n}={v:.2f}" for n, v in per_class.items()))
    print(f"  most confused: {most_confused(cm, names)}")
    print("  confusion (rows=true, cols=pred " + "/".join(names) + "):")
    print("\n".join("    " + " ".join(f"{c:4d}" for c in row) for row in cm))

    log = OUT_DIR / "cv_results.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "exp", "features", "model", "params", "cv_acc", "fold_mean", "fold_std",
                        *[f"recall_{n}" for n in names], "most_confused"])
        n_params = count_params(build_model(args.model, args.seq_len, Xtr.shape[2], len(labels)))
        w.writerow([datetime.now().strftime("%m-%d %H:%M"), args.exp,
                    args.features + ("+mirror" if args.mirror else "")
                    + ("+balanced" if args.balanced_loss else "")
                    + (f"+dailyW{args.daily_weight:g}" if args.daily_weight != 1 else "")
                    + (f"+wd{args.weight_decay:g}" if args.weight_decay else "")
                    + ("+std" if args.standardize else "")
                    + (f"+motion{args.motion_threshold:g}" if args.motion_override else "")
                    + (f"+T{args.seq_len}s{args.stride}"), args.model, n_params,
                    round(acc, 3), round(float(np.mean(fold_rows)), 3), round(float(np.std(fold_rows)), 3),
                    *[round(v, 2) for v in per_class.values()], most_confused(cm, names)])


def run_single(args, labels):
    X_train_raw = np.load(DATA_DIR / "X_train.npy")
    if X_train_raw.shape[1] != args.seq_len:
        raise ValueError(
            f"Dataset has {X_train_raw.shape[1]} frames per window, but --seq-len={args.seq_len}. "
            f"Rebuild it with: python scripts/p2_create_dataset.py --seq-len {args.seq_len} --stride {args.stride}"
        )
    Xtr, ytr = augment(X_train_raw, np.load(DATA_DIR / "y_train.npy"), args.mirror)
    Xtr = make_features(Xtr, args.features)
    Xva = make_features(np.load(DATA_DIR / "X_val.npy"), args.features)
    yva = np.load(DATA_DIR / "y_val.npy")
    feature_mean = feature_std = None
    if args.standardize:
        feature_mean, feature_std = fit_feature_scaler(Xtr)
        Xtr = apply_feature_scaler(Xtr, feature_mean, feature_std)
        Xva = apply_feature_scaler(Xva, feature_mean, feature_std)
    print(f"[{args.exp}] features={args.features} model={args.model} input={Xtr.shape[1:]}")
    r = train(Xtr, ytr, Xva, yva, args.model, len(labels), verbose=True,
              daily_weight=args.daily_weight, balanced_loss=args.balanced_loss,
              weight_decay=args.weight_decay)
    print(f"params: {count_params(r['model'])}")
    print(f"Best validation accuracy: {r['best_acc']:.3f} (epoch {r['best_epoch']}) | epoch 30: {r['last_acc']:.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(r["best_state"], MODEL_DIR / f"{args.exp}.pth")
    with open(MODEL_DIR / f"{args.exp}.json", "w", encoding="utf-8") as f:
        json.dump({"features": args.features, "model": args.model, "mirror": args.mirror,
                   "daily_weight": args.daily_weight, "balanced_loss": args.balanced_loss,
                   "weight_decay": args.weight_decay, "standardize": args.standardize,
                   "motion_override": args.motion_override,
                   "motion_threshold": args.motion_threshold,
                   "feature_mean": feature_mean.tolist() if feature_mean is not None else None,
                   "feature_std": feature_std.tolist() if feature_std is not None else None,
                   "seq_len": int(Xtr.shape[1]), "stride": args.stride,
                   "in_channels": int(Xtr.shape[2]), "best_epoch": r["best_epoch"]}, f, indent=2)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / f"{args.exp}_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(r["history"])
    print(f"Saved {MODEL_DIR / (args.exp + '.pth')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="experiment name, e.g. exp1_vel")
    parser.add_argument("--features", default="pos",
                        choices=["pos", "pos_vel", "rot", "rot_vel", "rot_upper_vel"])
    parser.add_argument("--mirror", action="store_true", help="add left-right mirrored training copies")
    parser.add_argument("--daily-weight", type=float, default=1.0,
                        help="loss weight for the daily class (>1 penalizes false triggers more)")
    parser.add_argument("--model", default="mlp",
                        choices=["mlp", "cnn", "small_cnn", "motion_cnn", "gru"])
    parser.add_argument("--balanced-loss", action="store_true",
                        help="weight classes inversely to their training-window counts")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="Adam weight decay for regularization")
    parser.add_argument("--standardize", action="store_true",
                        help="standardize per-channel features using training windows only")
    parser.add_argument("--motion-override", action="store_true",
                        help="classify reach windows with sustained late lateral wrist motion as pet")
    parser.add_argument("--motion-threshold", type=float, default=0.3,
                        help="normalized joint elbow/wrist late-window lateral speed threshold")
    parser.add_argument("--seq-len", type=int, default=30,
                        help="window length in frames (CV can read raw videos directly)")
    parser.add_argument("--stride", type=int, default=15,
                        help="window step in frames")
    parser.add_argument("--cv", action="store_true", help="5-fold video-level cross-validation")
    args = parser.parse_args()

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    run_cv(args, labels) if args.cv else run_single(args, labels)


if __name__ == "__main__":
    main()
