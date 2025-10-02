# Bike Gap Analyzer

A lightweight Python tool that measures inter-bike distance and time gaps directly from a single MP4 recording. The workflow combines YOLO object detection with simple multi-object tracking, a user-driven calibration step, and per-frame analytics to produce CSV output with centimeter distance and second-level time gaps.

## Features
- Interactive calibration: click two points with a known distance to turn pixel measurements into centimeters.
- Optional manual bounding-box selection if the automatic YOLO detection needs correction.
- Per-frame export (CSV) with timestamp, distance gap, time gap, and track identifiers.
- Optional real-time visual preview of detections for quick validation.

## Requirements
- Python 3.9 or newer (tested on macOS and Windows 10).
- GPU is optional; CPU inference works for 1080p footage with the default `yolov8n.pt` weights.

Install the dependencies into a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

The first run will download the specified YOLO weights from Ultralytics; subsequent runs use the cached copy.

## Usage

```bash
python bike_gap_analyzer.py --video /path/to/video.mp4 --output results.csv --show-preview
```

Key arguments:
- `--video` (required): path to the MP4 video that contains the two bikes.
- `--output`: CSV file to write measurements to (default `bike_gap_results.csv`).
- `--model`: YOLO weights path or model name (default `yolov8n.pt`).
- `--device`: `cpu` or `cuda` (default `cpu`).
- `--confidence`: detection confidence threshold (default `0.35`).
- `--show-preview`: enable a live OpenCV window showing tracked bikes and live metrics.
- `--skip-frames`: analyze every Nth frame (useful for quick dry runs).

## Workflow
1. **Calibration**: The first frame appears. Click twice on an object whose real-world length you know (e.g., 1 meter = 100 cm). Press space to confirm, then enter the real length in centimeters in the console. The tool converts pixel distances to centimeters.
2. **Initial bikes**: The script attempts to auto-detect the two bikes. Press `Y` to accept the suggested boxes, or `M` to draw them manually. If automatic detection fails, the tool falls back to manual mode.
3. **Processing**: Each frame is analyzed. The tool keeps the two strongest tracks, derives the motion direction, computes inter-bike distance, and estimates the time gap by comparing the trailing bike’s progress to the leading bike’s progress history.
4. **Results**: When processing finishes (or the preview is interrupted with `ESC`), the CSV file is written with columns:
   - `timestamp_s`
   - `distance_cm`
   - `time_gap_s`
   - `leading_track_id`
   - `trailing_track_id`

The time gap is computed as the difference between the current frame timestamp of the trailing bike and the earlier timestamp when the leading bike occupied the same projected position along the course. The distance gap is the Euclidean centroid separation converted via the calibration scale.

## Tips for Accurate Results
- Use the highest quality recording available (1080p or better) and mount the camera steadily to minimize motion blur.
- Perform the calibration using a long reference object aligned with the plane of motion to reduce perspective error.
- If the bikes are heavily occluded, rerun with `--show-preview` to ensure the tracker maintains both riders; consider lowering `--confidence` or using a larger YOLO model (`--model yolov8m.pt`) if needed.
- For very long clips, use `--skip-frames` during early experimentation to iterate faster, then rerun without skipping for the final measurement.

## Output Example

```
timestamp_s,distance_cm,time_gap_s,leading_track_id,trailing_track_id
0.00,45.3,0.32,0,1
0.03,44.8,0.31,0,1
...
```

## Windows Notes
- Ensure that the Microsoft Visual C++ Redistributable is installed (required by OpenCV).
- When running inside PowerShell or Command Prompt, activate the virtual environment using `venv\Scripts\activate` before executing the script.

## Troubleshooting
- If the YOLO download fails (e.g., offline environment), manually download the weights from [Ultralytics](https://github.com/ultralytics/ultralytics) and pass the local path with `--model`.
- To re-run calibration without restarting, simply quit (`ESC`) during the preview or processing phase and relaunch the script.

