"""Show every saved raw keypoint video in one synchronized Viser scene.

Run from the project root:
    python scripts/view_all_keypoints.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import viser

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.viser_test import POSE_CONNECTIONS


CLASS_COLORS = {
    "daily": (0.25, 0.75, 1.0),
    "greet": (1.0, 0.45, 0.35),
    "pet": (0.4, 0.9, 0.45),
    "reach": (1.0, 0.75, 0.2),
}


def load_sequence(path):
    """Read saved rows into a (frames, 33, 3) array, preserving frame order."""
    rows = np.load(path, allow_pickle=True)["data"]
    if rows.size == 0:
        raise ValueError(f"No detected poses in {path}")

    frame_ids = np.unique(rows[:, 0].astype(int))
    frames = []
    for frame_id in frame_ids:
        frame_rows = rows[rows[:, 0].astype(int) == frame_id]
        frame_rows = frame_rows[np.argsort(frame_rows[:, 1].astype(int))]
        points = frame_rows[:, 2:5].astype(np.float32)
        if points.shape == (33, 3):
            frames.append(points)

    if not frames:
        raise ValueError(f"No complete 33-landmark frames in {path}")
    return np.stack(frames)


def main():
    parser = argparse.ArgumentParser(description="View all saved keypoint sequences together.")
    parser.add_argument("--fps", type=float, default=30, help="Playback speed (default: 30).")
    parser.add_argument(
        "--split", choices=("train", "test", "all"), default="train",
        help="Keypoint folder to show (default: train).",
    )
    args = parser.parse_args()

    directories = {
        "train": [ROOT / "data" / "raw_keypoints"],
        "test": [ROOT / "data" / "test_keypoints"],
        "all": [ROOT / "data" / "raw_keypoints", ROOT / "data" / "test_keypoints"],
    }[args.split]

    files = sorted(
        (path for base in directories for path in base.glob("*/*.npz")),
        key=lambda path: (path.parent.name, path.stem),
    )
    if not files:
        raise SystemExit(f"No keypoint files found for split '{args.split}'.")

    sequences = []
    for path in files:
        try:
            sequences.append((path.parent.name, path.stem, load_sequence(path)))
        except ValueError as exc:
            print(f"Skipping {path.relative_to(ROOT)}: {exc}")

    if not sequences:
        raise SystemExit("No usable keypoint sequences were found.")

    server = viser.ViserServer()
    server.gui.add_markdown(
        "## All keypoint videos\n"
        f"Showing **{len(sequences)}** sequences from `{args.split}`. "
        "Each row is a class; each skeleton loops independently. "
        "Toggle playback below."
    )
    playing = server.gui.add_checkbox("Play", initial_value=True)
    server.gui.add_markdown("Rows are ordered by class; filenames appear above each skeleton.")

    spacing_x = 2.25
    spacing_z = 2.4
    class_order = list(dict.fromkeys(cls for cls, _, _ in sequences))
    class_counts = {
        cls: sum(1 for current, _, _ in sequences if current == cls)
        for cls in class_order
    }
    handles = []

    @server.on_client_connect
    def set_overview_camera(client):
        client.camera.position = np.array([0.0, 10.0, 16.0])
        client.camera.look_at = np.array([0.0, 0.0, 0.0])

    for i, (class_name, video_name, seq) in enumerate(sequences):
        row = class_order.index(class_name)
        col = sum(1 for c, _, _ in sequences[:i] if c == class_name)
        offset = np.array([
            (col - (class_counts[class_name] - 1) / 2) * spacing_x,
            0.0,
            (row - (len(class_order) - 1) / 2) * spacing_z,
        ], dtype=np.float32)
        rgb = CLASS_COLORS.get(class_name, (0.75, 0.75, 0.9))
        points = server.scene.add_point_cloud(
            name=f"/{i}_{class_name}_{video_name}/points",
            points=seq[0] + offset,
            colors=np.tile(np.asarray(rgb, dtype=np.float32), (33, 1)),
            point_size=0.045,
        )
        lines = server.scene.add_line_segments(
            name=f"/{i}_{class_name}_{video_name}/bones",
            points=np.asarray([[seq[0][a] + offset, seq[0][b] + offset]
                               for a, b in POSE_CONNECTIONS], dtype=np.float32),
            colors=np.tile(np.asarray(rgb, dtype=np.float32), (len(POSE_CONNECTIONS), 2, 1)),
            line_width=3.0,
        )
        server.scene.add_label(
            name=f"/{i}_{class_name}_{video_name}/label",
            text=f"{class_name}/{video_name}",
            position=offset + np.array([0, 1.95, 0], dtype=np.float32),
            font_size_mode="scene",
            font_scene_height=0.12,
        )
        handles.append((seq, offset, points, lines))

    print(f"Open http://localhost:{server.get_port()} to see {len(handles)} sequences.")
    frame_idx = 0
    while True:
        if playing.value:
            for seq, offset, point_handle, line_handle in handles:
                pts = seq[frame_idx % len(seq)] + offset
                point_handle.points = pts
                line_handle.points = np.asarray(
                    [[pts[a], pts[b]] for a, b in POSE_CONNECTIONS], dtype=np.float32
                )
            frame_idx += 1
        time.sleep(1.0 / max(args.fps, 1.0))


if __name__ == "__main__":
    main()
