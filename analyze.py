"""
Vehicle Proximity Analysis.

Detects and tracks vehicles in a video with a pretrained YOLO model, and for
each tracked vehicle finds the frame where it appears closest to the camera
(largest bounding-box area). Bounding boxes touching the frame border are
excluded from consideration since they may be partially cut off.

Outputs (into output/):
  - proximity_summary.csv / .json : one row per vehicle with its closest frame
  - closest_frames/vehicle_<id>.jpg : annotated still for each vehicle's closest frame
  - annotated_video.mp4 : full video with live tracking boxes/IDs drawn (mp4v)
  - annotated_video_h264.mp4 : same video re-encoded to H.264 for wide playback compatibility
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_PATH = "input_video.mp4"
OUTPUT_DIR = Path("output")
FRAMES_DIR = OUTPUT_DIR / "closest_frames"
MODEL_NAME = "yolov8n.pt"

# COCO class ids for vehicles.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# A box is considered "touching the border" if it comes within this many
# pixels of any frame edge.
BORDER_MARGIN = 2

# Detections below these thresholds are dropped as likely noise/false
# positives (too uncertain, or too small to be a real vehicle appearance).
MIN_CONFIDENCE = 0.3
MIN_AREA = 600  # pixels


def reencode_h264(src_path: Path, dst_path: Path):
    """Re-encode src_path (mp4v) to H.264 at dst_path using ffmpeg, if available."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        print("imageio-ffmpeg not available; skipping H.264 re-encode.")
        return
    try:
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(src_path), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", str(dst_path)],
            check=True, capture_output=True,
        )
        print(f"H.264 video: {dst_path}")
    except subprocess.CalledProcessError as e:
        print(f"H.264 re-encode failed: {e.stderr.decode(errors='ignore')[-500:]}")


def touches_border(x1, y1, x2, y2, width, height, margin=BORDER_MARGIN):
    return (
        x1 <= margin
        or y1 <= margin
        or x2 >= width - margin
        or y2 >= height - margin
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Vehicle Proximity Analysis")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="CPU-friendly quick-test mode: processes every 2nd frame. "
             "Faster but less accurate, especially for small/distant "
             "vehicles, and may select a neighboring frame instead of the "
             "exact closest one. Use the default mode for the "
             "highest-quality results.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    vid_stride = 2 if args.fast else 1

    print("Vehicle Proximity Analysis starting...", flush=True)
    if args.fast:
        print("FAST MODE ENABLED: processing every 2nd frame. Lower "
              "accuracy expected for small/distant vehicles, and the "
              "reported closest frame may be a neighboring frame rather "
              "than the exact closest one. Use default mode for "
              "highest-quality results.",
              flush=True)
    print(f"  video: {VIDEO_PATH}", flush=True)
    print(f"  model: {MODEL_NAME}", flush=True)

    if not Path(VIDEO_PATH).exists():
        print(f"ERROR: Input video not found: {VIDEO_PATH}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    FRAMES_DIR.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Failed to open video: {VIDEO_PATH} "
              "(file may be corrupt or use an unsupported codec)")
        cap.release()
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"Video opened OK: {width}x{height} @ {fps:.2f} fps, "
          f"~{total_frames} frames", flush=True)

    print(f"Loading YOLO model: {MODEL_NAME}...", flush=True)
    try:
        model = YOLO(MODEL_NAME)
    except Exception as e:
        print(f"ERROR: Failed to load YOLO model '{MODEL_NAME}': {e}")
        sys.exit(1)
    print("Model loaded.", flush=True)

    # best[track_id] = dict with area, frame_idx, bbox, confidence, cls_name, frame_image
    best = {}

    # When frames are skipped (vid_stride > 1), write the annotated video at a
    # proportionally lower fps so its real-time duration still matches the
    # source video instead of playing back faster.
    video_writer = cv2.VideoWriter(
        str(OUTPUT_DIR / "annotated_video.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / vid_stride,
        (width, height),
    )

    results = model.track(
        source=VIDEO_PATH,
        classes=list(VEHICLE_CLASSES.keys()),
        persist=True,
        stream=True,
        tracker="bytetrack.yaml",
        verbose=False,
        vid_stride=vid_stride,
    )

    print("Processing frames...", flush=True)
    processed_count = -1
    for result in results:
        processed_count += 1
        # Real index into the original (unstrided) video, since vid_stride
        # skips frames internally but frame numbers/timestamps must stay
        # aligned to the source video.
        frame_idx = processed_count * vid_stride
        if processed_count % 50 == 0:
            print(f"  frame {frame_idx}/{total_frames} "
                  f"({len(best)} vehicle(s) tracked so far)...", flush=True)
        frame = result.orig_img
        annotated = frame.copy()

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id, conf, cls_id in zip(xyxy, ids, confs, clss):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                cls_name = VEHICLE_CLASSES.get(cls_id, "vehicle")
                area = (x2 - x1) * (y2 - y1)

                # Drop low-confidence and tiny detections as likely noise/false positives.
                if conf < MIN_CONFIDENCE or area < MIN_AREA:
                    continue

                # Draw live tracking box on every frame regardless of border status.
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated,
                    f"ID {track_id}",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                if touches_border(x1, y1, x2, y2, width, height):
                    continue

                if track_id not in best or area > best[track_id]["area"]:
                    best[track_id] = {
                        "area": area,
                        "frame_idx": frame_idx,
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(conf),
                        "cls_name": cls_name,
                        "frame_image": frame.copy(),
                    }

        video_writer.write(annotated)

    video_writer.release()
    reencode_h264(OUTPUT_DIR / "annotated_video.mp4", OUTPUT_DIR / "annotated_video_h264.mp4")

    if not best:
        print("No vehicles with a valid (non-border) closest frame were found.")
        print(f"Video processed: {processed_count + 1} frame(s) analyzed "
              f"(video frames 0-{frame_idx} of {total_frames}), "
              "but no qualifying detections.")
        # Still emit empty summary files so downstream consumers don't break.
        with open(OUTPUT_DIR / "proximity_summary.csv", "w", newline="") as f:
            csv.writer(f).writerow(
                ["vehicle_id", "vehicle_type", "closest_frame", "timestamp_sec",
                 "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_area_px", "confidence"]
            )
        with open(OUTPUT_DIR / "proximity_summary.json", "w") as f:
            json.dump([], f, indent=2)
        return

    rows = []
    for track_id in sorted(best.keys()):
        info = best[track_id]
        x1, y1, x2, y2 = info["bbox"]
        timestamp = info["frame_idx"] / fps
        rows.append({
            "vehicle_id": int(track_id),
            "vehicle_type": info["cls_name"],
            "closest_frame": info["frame_idx"],
            "timestamp_sec": round(timestamp, 3),
            "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
            "bbox_area_px": info["area"],
            "confidence": round(info["confidence"], 3),
        })

        # Save annotated still for this vehicle's closest frame.
        still = info["frame_image"].copy()
        cv2.rectangle(still, (x1, y1), (x2, y2), (0, 0, 255), 3)
        label = f"ID {track_id} ({info['cls_name']}) frame {info['frame_idx']} t={timestamp:.2f}s conf={info['confidence']:.2f}"
        cv2.putText(still, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(FRAMES_DIR / f"vehicle_{track_id}.jpg"), still)

    with open(OUTPUT_DIR / "proximity_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(OUTPUT_DIR / "proximity_summary.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(f"Processed {processed_count + 1} frame(s) analyzed "
          f"(video frames 0-{frame_idx} of {total_frames}).")
    print(f"Tracked {len(rows)} vehicle(s) with a valid closest frame.")
    print(f"Summary: {OUTPUT_DIR / 'proximity_summary.csv'}")
    print(f"Annotated stills: {FRAMES_DIR}/")
    print(f"Annotated video: {OUTPUT_DIR / 'annotated_video.mp4'}")


if __name__ == "__main__":
    main()
