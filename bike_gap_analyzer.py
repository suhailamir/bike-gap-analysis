#!/usr/bin/env python3
"""Bike gap analysis tool using YOLO detection and simple tracking."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    centroid: np.ndarray
    misses: int = 0
    origin: Optional[np.ndarray] = None
    progress_history: List[Tuple[float, float]] = field(default_factory=list)
    last_progress: float = field(default_factory=lambda: -float("inf"))

    def update(self, bbox: np.ndarray) -> None:
        self.bbox = bbox
        self.centroid = bbox_to_centroid(bbox)
        self.misses = 0
        if self.origin is None:
            self.origin = self.centroid.copy()

    def step_miss(self) -> None:
        self.misses += 1

    def record_progress(self, timestamp: float, progress: float) -> None:
        if self.last_progress == -float("inf"):
            self.last_progress = progress
        else:
            self.last_progress = max(progress, self.last_progress)
        self.progress_history.append((timestamp, self.last_progress))


def bbox_to_centroid(bbox: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)

    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def detect_bikes(model: YOLO, frame: np.ndarray, conf_threshold: float) -> List[Tuple[np.ndarray, float]]:
    results = model(frame, conf=conf_threshold, verbose=False)
    detections: List[Tuple[np.ndarray, float]] = []
    for result in results:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            if label != "bicycle":
                continue
            xyxy = box.xyxy[0].detach().cpu().numpy().astype(np.float32)
            conf = float(box.conf[0])
            detections.append((xyxy, conf))
    detections.sort(key=lambda item: item[1], reverse=True)
    return detections


def match_detections_to_tracks(
    tracks: Sequence[Track],
    detections: Sequence[np.ndarray],
    iou_threshold: float = 0.2,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    matches: List[Tuple[int, int]] = []
    used_tracks: set[int] = set()
    used_dets: set[int] = set()

    for t_idx, track in enumerate(tracks):
        best_iou = 0.0
        best_det = -1
        for d_idx, det in enumerate(detections):
            if d_idx in used_dets:
                continue
            score = iou(track.bbox, det)
            if score > best_iou:
                best_iou = score
                best_det = d_idx
        if best_det >= 0 and best_iou >= iou_threshold:
            matches.append((t_idx, best_det))
            used_tracks.add(t_idx)
            used_dets.add(best_det)

    unmatched_tracks = [idx for idx in range(len(tracks)) if idx not in used_tracks]
    unmatched_detections = [idx for idx in range(len(detections)) if idx not in used_dets]
    return matches, unmatched_tracks, unmatched_detections


def calibrate_scale(first_frame: np.ndarray) -> float:
    window_name = "Calibration"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    display_frame = first_frame.copy()
    points: List[Tuple[int, int]] = []

    def handle_click(event, x, y, _flags, _params) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= 2:
                points.clear()
            points.append((x, y))

    cv2.setMouseCallback(window_name, handle_click)
    instructions = (
        "Click two points with known real-world distance. Press SPACE to confirm, R to reset."
    )

    while True:
        frame = display_frame.copy()
        cv2.putText(frame, instructions, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if points:
            for pt in points:
                cv2.circle(frame, pt, 5, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(frame, points[0], points[1], (255, 0, 0), 2)
            pixel_distance = math.dist(points[0], points[1])
            text = f"Pixels: {pixel_distance:.2f}"
            cv2.putText(frame, text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (32, 13):
            if len(points) == 2:
                break
        elif key == 27:  # ESC
            cv2.destroyWindow(window_name)
            raise SystemExit("Calibration aborted.")

    cv2.destroyWindow(window_name)

    pixel_distance = math.dist(points[0], points[1])
    while True:
        try:
            real_length_cm = float(
                input("Enter the real-world distance between the two points (in centimeters): ").strip()
            )
            if real_length_cm <= 0:
                print("Please enter a positive value.")
                continue
            break
        except ValueError:
            print("Invalid number, try again.")
        except KeyboardInterrupt as exc:
            raise SystemExit("Calibration aborted by user.") from exc

    cm_per_pixel = real_length_cm / pixel_distance
    print(f"Calibration complete: 1 pixel = {cm_per_pixel:.4f} cm")
    return cm_per_pixel


def prompt_manual_boxes(frame: np.ndarray) -> List[np.ndarray]:
    cv2.namedWindow("Manual Selection", cv2.WINDOW_NORMAL)
    print("Draw bounding boxes around each bike. Press ENTER when done, ESC to cancel.")
    rois = cv2.selectROIs("Manual Selection", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Manual Selection")
    if rois is None or len(rois) < 2:
        raise SystemExit("At least two bounding boxes are required.")
    boxes = []
    for idx in range(2):
        x, y, w, h = rois[idx]
        boxes.append(np.array([x, y, x + w, y + h], dtype=np.float32))
    return boxes


def choose_initial_boxes(
    frame: np.ndarray, model: YOLO, conf_threshold: float
) -> List[np.ndarray]:
    detections = detect_bikes(model, frame, conf_threshold)
    window_name = "Initial Bike Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    if len(detections) >= 2:
        preview = frame.copy()
        for idx, (box, conf) in enumerate(detections[:2]):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                preview,
                f"Bike {idx + 1}: {conf:.2f}",
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        cv2.putText(
            preview,
            "Press Y to accept boxes, M for manual selection, ESC to exit.",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window_name, preview)
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("y"), ord("Y")):
                cv2.destroyWindow(window_name)
                return [detections[0][0], detections[1][0]]
            if key in (ord("m"), ord("M")):
                cv2.destroyWindow(window_name)
                return prompt_manual_boxes(frame)
            if key == 27:
                cv2.destroyWindow(window_name)
                raise SystemExit("User aborted initial box selection.")
    else:
        print("Automatic detection found fewer than two bikes. Switching to manual selection.")
        cv2.destroyWindow(window_name)
        return prompt_manual_boxes(frame)

    cv2.destroyWindow(window_name)
    raise SystemExit("Unable to select initial boxes.")


def compute_direction_vector(motion_history: List[np.ndarray], track_origins: List[np.ndarray]) -> np.ndarray:
    direction = np.zeros(2, dtype=np.float32)
    if motion_history:
        direction = np.mean(motion_history, axis=0)
    if np.linalg.norm(direction) < 1e-3 and track_origins:
        deltas = [origin for origin in track_origins if np.linalg.norm(origin) > 1e-3]
        if deltas:
            direction = np.mean(deltas, axis=0)
    if np.linalg.norm(direction) < 1e-3:
        direction = np.array([1.0, 0.0], dtype=np.float32)
    return direction / np.linalg.norm(direction)


def ensure_monotonic(history: List[Tuple[float, float]]) -> None:
    best = -float("inf")
    for idx, (ts, val) in enumerate(history):
        if val < best:
            history[idx] = (ts, best)
        else:
            best = val


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure time and distance gap between two bikes in a video.")
    parser.add_argument("--video", required=True, help="Path to the input MP4 video.")
    parser.add_argument("--output", default="bike_gap_results.csv", help="Path to write the CSV results.")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model weights to use (local path or model name).",
    )
    parser.add_argument("--device", default="cpu", help="Computation device for YOLO (cpu or cuda).")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Visualize tracking while processing (press ESC to quit preview).",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=0,
        help="Optionally skip N frames between analyses to speed up processing.",
    )
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps:.2f}, total frames: {frame_count}")

    success, first_frame = cap.read()
    if not success:
        raise SystemExit("Failed to read the first frame from the video.")

    cm_per_pixel = calibrate_scale(first_frame)

    print("Loading YOLO model... (first run may download weights)")
    model = YOLO(args.model)
    model.to(args.device)

    initial_boxes = choose_initial_boxes(first_frame, model, args.confidence)
    tracks: List[Track] = []
    for idx, box in enumerate(initial_boxes):
        centroid = bbox_to_centroid(box)
        track = Track(track_id=idx, bbox=box.copy(), centroid=centroid)
        track.origin = centroid.copy()
        tracks.append(track)

    global_origin = np.mean([track.centroid for track in tracks], axis=0)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    motion_history: List[np.ndarray] = []
    prev_centroids: dict[int, np.ndarray] = {}
    next_track_id = len(tracks)

    results_rows: List[Tuple[float, float, float, int, int]] = []
    direction_vector = np.array([1.0, 0.0], dtype=np.float32)

    frame_index = -1
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            frame_index += 1
            if args.skip_frames > 0 and frame_index % (args.skip_frames + 1) != 0:
                continue

            timestamp = frame_index / fps
            detection_results = detect_bikes(model, frame, args.confidence)
            detection_boxes = [det[0] for det in detection_results[:4]]  # keep top detections

            matches, unmatched_tracks, unmatched_detections = match_detections_to_tracks(tracks, detection_boxes)

            for track_idx, det_idx in matches:
                tracks[track_idx].update(detection_boxes[det_idx])

            for track_idx in unmatched_tracks:
                tracks[track_idx].step_miss()

            for det_idx in unmatched_detections:
                if len(tracks) >= 2:
                    continue
                new_track = Track(
                    track_id=next_track_id,
                    bbox=detection_boxes[det_idx],
                    centroid=bbox_to_centroid(detection_boxes[det_idx]),
                )
                new_track.origin = new_track.centroid.copy()
                tracks.append(new_track)
                next_track_id += 1

            active_tracks = [track for track in tracks if track.misses <= 10]
            if len(active_tracks) < 2:
                if args.show_preview:
                    preview = frame.copy()
                    cv2.putText(
                        preview,
                        "Tracking lost for one of the bikes...",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow("Processing", preview)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                continue

            active_tracks = sorted(active_tracks, key=lambda tr: (tr.misses, tr.track_id))[:2]

            for track in active_tracks:
                last_centroid = prev_centroids.get(track.track_id)
                prev_centroids[track.track_id] = track.centroid.copy()
                if last_centroid is not None:
                    delta = track.centroid - last_centroid
                    if np.linalg.norm(delta) > 1.0:
                        motion_history.append(delta)
            if len(motion_history) > 50:
                motion_history = motion_history[-50:]

            direction_vector = compute_direction_vector(
                motion_history, [track.centroid - track.origin for track in active_tracks if track.origin is not None]
            )

            for track in active_tracks:
                relative_position = track.centroid - global_origin
                progress = float(np.dot(relative_position, direction_vector))
                track.record_progress(timestamp, progress)
                ensure_monotonic(track.progress_history)

            sorted_tracks = sorted(active_tracks, key=lambda tr: tr.last_progress, reverse=True)
            leading, trailing = sorted_tracks[0], sorted_tracks[1]

            progress_values = [val for _, val in leading.progress_history]
            time_values = [ts for ts, _ in leading.progress_history]
            trailing_progress = trailing.last_progress
            time_gap = None
            if progress_values:
                idx = bisect_left(progress_values, trailing_progress)
                if idx >= len(time_values):
                    idx = len(time_values) - 1
                lead_time = time_values[idx]
                time_gap = max(0.0, timestamp - lead_time)

            pixel_gap = float(np.linalg.norm(leading.centroid - trailing.centroid))
            distance_cm = pixel_gap * cm_per_pixel
            time_gap_value = time_gap if time_gap is not None else float("nan")
            results_rows.append((timestamp, distance_cm, time_gap_value, leading.track_id, trailing.track_id))

            if args.show_preview:
                overlay = frame.copy()
                colors = [(0, 255, 0), (0, 165, 255)]
                for idx, track in enumerate(sorted_tracks):
                    x1, y1, x2, y2 = track.bbox.astype(int)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), colors[idx], 2)
                    cv2.putText(
                        overlay,
                        f"Track {track.track_id}",
                        (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        colors[idx],
                        2,
                    )
                cv2.putText(
                    overlay,
                    f"Distance: {distance_cm:.1f} cm",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                if time_gap is not None:
                    cv2.putText(
                        overlay,
                        f"Time gap: {time_gap:.2f} s",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                cv2.imshow("Processing", overlay)
                if cv2.waitKey(1) & 0xFF == 27:
                    print("Preview interrupted by user.")
                    break
    finally:
        cap.release()
        if args.show_preview:
            cv2.destroyWindow("Processing")

    if not results_rows:
        raise SystemExit("No frames produced valid measurements. Check detections and try again.")

    header = ["timestamp_s", "distance_cm", "time_gap_s", "leading_track_id", "trailing_track_id"]
    with open(args.output, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        writer.writerows(results_rows)

    print(f"Wrote {len(results_rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
