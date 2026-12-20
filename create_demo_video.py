"""Create a short demo MP4 with video-level predictions over the source clips.

Run p1 extraction and p5 evaluation first. The evaluation CSV must contain
video, true, pred, confidence, and correct columns. Correct predictions are
shown in green; mistakes are shown in red with the true label underneath.

Example:
    python scripts/create_demo_video.py --results results/exp14_upper60_test_videos.csv
    python scripts/create_demo_video.py --results results/exp14_upper60_test_videos.csv \
        --clip greet/greet_test_1 --clip reach/reach_test_1 \
        --clip pet/pet_test_1 --clip daily/daily_test_1_cloth
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "test_videos"
CLASS_ORDER = ("greet", "reach", "pet", "daily")
CLASS_KO = {
    "greet": "인사하기",
    "reach": "손 내밀기",
    "pet": "쓰다듬기",
    "daily": "일상 동작",
}
GREEN = (36, 166, 91)
RED = (211, 61, 61)
WHITE = (255, 255, 255)
INK = (24, 31, 38)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\malgun.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def label_text(label: str) -> str:
    meaning = CLASS_KO.get(label, label)
    return f"{meaning} ({label})"


def draw_panel(frame_bgr: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Draw readable Korean/English text on the original BGR frame."""
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    width, height = image.size
    pad = max(18, width // 40)
    title_font = load_font(max(30, width // 24))
    sub_font = load_font(max(22, width // 38))
    measured = []
    for i, (text, color) in enumerate(lines):
        font = title_font if i == 0 else sub_font
        box = font.getbbox(text)
        measured.append((text, color, font, box[3] - box[1]))
    panel_h = pad * 2 + sum(item[3] for item in measured) + pad * (len(measured) - 1)
    panel_w = min(width - 2 * pad, int(width * 0.83))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(
        (pad // 2, pad // 2, panel_w, panel_h),
        radius=max(12, width // 60),
        fill=(12, 18, 24, 218),
    )
    y = pad
    for text, color, font, line_h in measured:
        draw.text((pad, y), text, font=font, fill=(*color, 255), stroke_width=0)
        y += line_h + pad
    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


def draw_intro(frame_size: tuple[int, int], seconds: float, fps: float) -> list[np.ndarray]:
    width, height = frame_size
    font_title = load_font(max(34, width // 20))
    font_body = load_font(max(24, width // 32))
    frames: list[np.ndarray] = []
    for _ in range(max(1, int(round(seconds * fps)))):
        image = Image.new("RGB", (width, height), (248, 250, 251))
        draw = ImageDraw.Draw(image)
        draw.text((width * 0.08, height * 0.10), "행동 라벨", font=font_title, fill=INK)
        labels = [
            ("greet", "인사하기"),
            ("reach", "손 내밀기"),
            ("pet", "쓰다듬기"),
            ("daily", "일상 동작"),
        ]
        y = int(height * 0.27)
        for code, meaning in labels:
            draw.text((width * 0.10, y), f"{code}  |  {meaning}", font=font_body, fill=INK)
            y += int(height * 0.12)
        frames.append(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    return frames


def read_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"video", "true", "pred", "confidence", "correct"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")
    return rows


def choose_rows(
    rows: list[dict[str, str]], requested: list[str], max_errors: int,
    correct_per_class: int,
) -> list[dict[str, str]]:
    if requested:
        by_name = {}
        for row in rows:
            key = str(Path(row["video"]).with_suffix("")).replace("\\", "/")
            by_name[key] = row
        selected = []
        for item in requested:
            key = item.replace("\\", "/").removesuffix(".npz")
            if key not in by_name:
                raise ValueError(f"Clip not found in prediction CSV: {item}")
            selected.append(by_name[key])
        return selected

    selected = []
    used = set()
    for cls in CLASS_ORDER:
        candidates = [r for r in rows if r["true"] == cls and r["correct"].lower() == "true"]
        if not candidates:
            candidates = [r for r in rows if r["true"] == cls]
        selected.extend(candidates[:correct_per_class])
        used.update(row["video"] for row in candidates[:correct_per_class])
    errors = [r for r in rows if r["correct"].lower() != "true" and r["video"] not in used]
    selected.extend(errors[:max_errors])
    return selected


def source_video(row: dict[str, str]) -> Path:
    rel = Path(row["video"])
    cls, stem = rel.parent.name, rel.stem
    matches = sorted((VIDEO_DIR / cls).glob(stem + ".*"))
    matches = [p for p in matches if p.suffix.lower() in {".mov", ".mp4", ".avi", ".mkv"}]
    if not matches:
        raise FileNotFoundError(f"No source video found for {row['video']} under {VIDEO_DIR}")
    return matches[0]


def open_oriented(path: Path) -> tuple[cv2.VideoCapture, float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open source video: {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    ok, first = cap.read()
    if not ok:
        cap.release()
        raise OSError(f"Could not read source video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return cap, fps, (first.shape[1], first.shape[0])


def letterbox(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x, y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def annotated_frames(row: dict[str, str], target_size: tuple[int, int], max_seconds: float):
    path = source_video(row)
    cap, source_fps, _ = open_oriented(path)
    correct = row["correct"].lower() == "true"
    pred = row["pred"]
    true = row["true"]
    confidence = float(row["confidence"])
    color = GREEN if correct else RED
    lines = [(f"PREDICTED: {label_text(pred)}", color),
             (f"Confidence: {confidence:.3f}", WHITE)]
    if not correct:
        lines.append((f"TRUE: {label_text(true)}", WHITE))
    limit = int(round(max_seconds * source_fps)) if max_seconds > 0 else None
    count = 0
    try:
        while limit is None or count < limit:
            ok, frame = cap.read()
            if not ok:
                break
            frame = letterbox(frame, target_size)
            yield draw_panel(frame, lines)
            count += 1
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlay video-level labels on source test videos.")
    parser.add_argument("--results", required=True, help="CSV produced by p5_evaluate.py")
    parser.add_argument("--output", default="results/demo_annotated.mp4")
    parser.add_argument("--clip", action="append", default=[],
                        help="CSV video key, for example pet/pet_test_1; may be repeated")
    parser.add_argument("--intro-seconds", type=float, default=4.0)
    parser.add_argument("--max-seconds", type=float, default=8.0,
                        help="maximum duration per source clip; 0 keeps each full clip")
    parser.add_argument("--max-errors", type=int, default=3,
                        help="when --clip is omitted, append up to this many real errors")
    parser.add_argument("--correct-per-class", type=int, default=2,
                        help="when --clip is omitted, include up to this many correct clips per class")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = ROOT / results_path
    rows = read_results(results_path)
    selected = choose_rows(rows, args.clip, args.max_errors, args.correct_per_class)
    if not selected:
        raise RuntimeError("No videos were selected from the prediction CSV.")

    first_cap, _, frame_size = open_oriented(source_video(selected[0]))
    first_cap.release()
    fps = 30.0
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size
    )
    if not writer.isOpened():
        raise OSError(f"Could not create output MP4: {output}")

    try:
        for frame in draw_intro(frame_size, max(0.0, args.intro_seconds), fps):
            writer.write(frame)
        for row in selected:
            print(f"{row['video']}: true={row['true']} pred={row['pred']} "
                  f"confidence={float(row['confidence']):.3f} correct={row['correct']}")
            for frame in annotated_frames(row, frame_size, args.max_seconds):
                writer.write(frame)
    finally:
        writer.release()

    mistakes = sum(r["correct"].lower() != "true" for r in selected)
    print(f"Saved: {output}")
    if mistakes == 0:
        print("No actual model failure was present in the selected prediction rows; no red failure scene was added.")
        print("Add a new non-training video, re-extract and evaluate it, then regenerate the demo from that CSV.")


if __name__ == "__main__":
    main()
