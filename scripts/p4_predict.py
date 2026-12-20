
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.viser_test import PoseViser
from importlib import import_module
from my_models import (apply_feature_scaler, apply_motion_override, build_model,
                       make_features)

# Import the same model used during training
ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

TEST_DIR = ROOT / "data" / "test_keypoints"

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(npz_path):
    """Load MediaPipe keypoints: (T, 33, 3)."""

    data = np.load(npz_path, allow_pickle=True)["data"]

    df = pd.DataFrame(
        data,
        columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )

    frames = []

    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)

        if points.shape == (33, 3):
            frames.append(points)

    return np.asarray(frames, dtype=np.float32)


def create_sequences(motion, seq_length=SEQ_LENGTH, stride=STRIDE):
    """Convert (T, 33, 3) to (N, seq_length, 99)."""

    sequences = []

    for start in range(0, len(motion) - seq_length + 1, stride):
        clip = motion[start:start + seq_length]
        sequences.append(clip.reshape(seq_length, 99))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)


def center_on_toe_midpoint(motion):
    """Translate each 3D pose so the midpoint of both toe landmarks is origin.

    MediaPipe Pose landmark 31 is the left foot index and 32 is the right
    foot index. This transform is for display/export only; classification uses
    the original motion so the trained model input remains unchanged.
    """
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Expected motion shape (T, 33, 3), got {motion.shape}")
    toe_midpoint = motion[:, [31, 32], :].mean(axis=1, keepdims=True)
    return (motion - toe_midpoint).astype(np.float32)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        help="keypoint file (.npz), e.g. data/test_keypoints/pet/pet_test_1.npz; "
             "if omitted, a file picker opens"
    )
    parser.add_argument("--no-view", action="store_true",
                        help="print the prediction only, without the 3D viewer")
    parser.add_argument("--exp", default="exp14_upper60",
                        help="checkpoint experiment name; use 'baseline' for the professor MLP")
    parser.add_argument("--port", type=int, default=4242,
                        help="local Viser dashboard port (default: 4242)")
    args = parser.parse_args()
    if args.input:
        INPUT_PATH = Path(args.input).resolve()
    else:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            selected = filedialog.askopenfilename(
                title="예측할 키포인트 파일 선택",
                initialdir=TEST_DIR,
                filetypes=[("Keypoint files", "*.npz"), ("All files", "*.*")],
            )
            root.destroy()
        except Exception as exc:
            raise SystemExit(
                "파일 선택 창을 열 수 없습니다. --input 옵션으로 npz 파일 경로를 지정하세요."
            ) from exc
        if not selected:
            raise SystemExit("파일 선택이 취소되었습니다.")
        INPUT_PATH = Path(selected).resolve()
    if not INPUT_PATH.exists():
        found = sorted(TEST_DIR.glob("*/*.npz"))
        raise SystemExit(
            f"Not found: {INPUT_PATH}\nAvailable test files:\n"
            + "\n".join(f"  {p.relative_to(ROOT)}" for p in found)
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}

    # Load the selected model and its matching feature transform.
    if args.exp == "baseline":
        model = ActionMLP(num_classes=len(labels)).to(device)
        model_path = MODEL_PATH
        features = "pos"
        feature_mean = feature_std = None
        seq_len, stride = SEQ_LENGTH, STRIDE
        motion_override, motion_threshold = False, 0.3
    else:
        config_path = ROOT / "checkpoints" / f"{args.exp}.json"
        model_path = ROOT / "checkpoints" / f"{args.exp}.pth"
        if not config_path.exists() or not model_path.exists():
            raise SystemExit(f"Missing checkpoint/config for experiment '{args.exp}'.")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        features = config["features"]
        feature_mean, feature_std = config.get("feature_mean"), config.get("feature_std")
        motion_override = bool(config.get("motion_override", False))
        motion_threshold = float(config.get("motion_threshold", 0.3))
        seq_len = int(config.get("seq_len", SEQ_LENGTH))
        stride = int(config.get("stride", STRIDE))
        model = build_model(config["model"], config["seq_len"], config["in_channels"],
                            len(labels)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # Load and prepare input
    motion = load_raw_keypoints(INPUT_PATH)
    sequences = create_sequences(motion, seq_length=seq_len, stride=stride)

    features_array = make_features(sequences, features)
    motion_features = features_array.copy()
    if feature_mean is not None and feature_std is not None:
        features_array = apply_feature_scaler(features_array, feature_mean, feature_std)
    X = torch.from_numpy(features_array).to(device)

    # Predict
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    if motion_override:
        probabilities = torch.from_numpy(apply_motion_override(
            probabilities.cpu().numpy(), motion_features,
            labels["pet"], labels["reach"], threshold=motion_threshold
        )).to(device)

    # Average probabilities across all windows
    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]
    display_motion = center_on_toe_midpoint(motion)

    print(f"\nInput: {INPUT_PATH.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")


    if args.no_view:
        return

    vis = PoseViser(fps=30, port=args.port)

    vis.server.gui.set_panel_label("행동 인식 결과")
    with vis.server.gui.add_folder("최종 예측", order=-3):
        vis.server.gui.add_text(
            "예측 동작", initial_value=predicted_label, disabled=True, order=0
        )
        vis.server.gui.add_number(
            "신뢰도 (%)",
            initial_value=float(avg_probabilities[predicted_id].item() * 100),
            min=0.0, max=100.0, step=0.1, disabled=True, order=1,
        )

    with vis.server.gui.add_folder("클래스별 확률 (%)", order=-2):
        for class_id in range(len(labels)):
            class_name = id_to_label[class_id]
            vis.server.gui.add_number(
                class_name,
                initial_value=float(avg_probabilities[class_id].item() * 100),
                min=0.0, max=100.0, step=0.1, disabled=True, order=class_id,
            )

    with vis.server.gui.add_folder("입력 정보", order=-1):
        vis.server.gui.add_text("파일", initial_value=INPUT_PATH.name,
                                disabled=True, order=0)
        vis.server.gui.add_number("검출 프레임", initial_value=len(motion),
                                  min=0, step=1, disabled=True, order=1)
        vis.server.gui.add_number("분석 구간 수", initial_value=len(sequences),
                                  min=0, step=1, disabled=True, order=2)

    vis.play_sequence(display_motion)


if __name__ == "__main__":
    main()
