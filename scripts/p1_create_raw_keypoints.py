# scripts/p1_create_raw_keypoints.py
"""
Extract MediaPipe 3D world keypoints from every video, organized by class folder.

    data/raw_videos/<class>/*.mp4   ->  data/raw_keypoints/<class>/<name>.npz   (train/val)
    data/test_videos/<class>/*.mp4  ->  data/test_keypoints/<class>/<name>.npz  (test)

Each .npz stores `data` with rows: frame, landmark, x, y, z, visibility.
Frames where no person is detected are skipped (the frame column keeps the
original frame number). A per-video log is written to data/keypoint_log.csv.

Usage:
    python scripts/p1_create_raw_keypoints.py              # skip videos already extracted
    python scripts/p1_create_raw_keypoints.py --overwrite  # re-extract everything
"""

import argparse
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

# (video source dir, keypoint output dir)
SPLITS = {
    "train": (os.path.join(DATA_DIR, "raw_videos"), os.path.join(DATA_DIR, "raw_keypoints")),
    "test": (os.path.join(DATA_DIR, "test_videos"), os.path.join(DATA_DIR, "test_keypoints")),
}
LOG_PATH = os.path.join(DATA_DIR, "keypoint_log.csv")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def extract_3d_keypoints(video_path, dir_path, name):
    """Run BlazePose on one video and save its world landmarks to <dir_path>/<name>.npz."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    # Phone videos are stored landscape with a rotation tag (270 deg here). OpenCV's
    # auto-rotation was off, so MediaPipe saw the person lying sideways, which
    # swapped/lost the active arm. Apply the tag so frames are upright.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    pose_rows = []
    frame_idx = 0
    detected = 0

    # A fresh model per video so tracking state never carries over between videos.
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_model:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })
            frame_idx += 1
    cap.release()

    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")
    df = pd.DataFrame(pose_rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    np.savez(out_path, data=df.to_numpy())

    return {
        "frames": frame_idx or total_frames,
        "detected": detected,
        "fps": round(fps, 2),
        "seconds": round(frame_idx / fps, 2) if fps else None,
    }


def find_videos(video_dir):
    """Yield (class_name, video_path) for every video under video_dir/<class>/."""
    if not os.path.isdir(video_dir):
        return
    for class_name in sorted(os.listdir(video_dir)):
        class_dir = os.path.join(video_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for file in sorted(os.listdir(class_dir)):
            if os.path.splitext(file)[1].lower() in VIDEO_EXTS:
                yield class_name, os.path.join(class_dir, file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true",
                        help="re-extract videos that already have an .npz")
    args = parser.parse_args()

    log_rows = []
    if os.path.exists(LOG_PATH):
        log_rows = pd.read_csv(LOG_PATH).to_dict("records")

    for split, (video_dir, keypoint_dir) in SPLITS.items():
        videos = list(find_videos(video_dir))
        print(f"\n[{split}] {len(videos)} videos in {video_dir}")

        for class_name, video_path in tqdm(videos, desc=split, ascii=True):
            name = os.path.splitext(os.path.basename(video_path))[0]
            out_dir = os.path.join(keypoint_dir, class_name)
            out_path = os.path.join(out_dir, f"{name}.npz")
            key = (split, class_name, os.path.basename(video_path))

            if os.path.exists(out_path) and not args.overwrite:
                continue

            info = extract_3d_keypoints(video_path, out_dir, name)
            rate = info["detected"] / max(info["frames"], 1)
            tqdm.write(f"  {class_name}/{name}: {info['detected']}/{info['frames']} frames "
                       f"detected ({rate:.0%}), {info['seconds']}s @ {info['fps']}fps")
            if rate < 0.8:
                tqdm.write("    ! low detection rate - check framing / occlusion in this video")

            log_rows = [r for r in log_rows if (r["split"], r["class"], r["video"]) != key]
            log_rows.append({"split": split, "class": class_name, "video": key[2], **info,
                             "detect_rate": round(rate, 3)})

    if log_rows:
        pd.DataFrame(log_rows).sort_values(["split", "class", "video"]).to_csv(LOG_PATH, index=False)
        print(f"\nLog saved → {LOG_PATH}")


if __name__ == "__main__":
    main()
