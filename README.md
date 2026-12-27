# Automated Object Detection System for Drone Imagery Using YOLOv8

[![CI](https://github.com/romanbelowski/diploma-mvp/actions/workflows/ci.yml/badge.svg)](https://github.com/romanbelowski/diploma-mvp/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A minimal viable prototype (MVP) for an automated object detection system designed specifically for aerial images captured by drones. This system utilizes a custom-trained YOLOv8 model to identify objects in drone footage.

## Overview

This project focuses on developing a practical and efficient object detection solution for drone imagery. It leverages the power of the YOLOv8 architecture, fine-tuned on a custom dataset annotated with Label Studio, to achieve high accuracy in detecting relevant objects from aerial perspectives. The implementation prioritizes real-world performance and avoids unnecessary complexity, making it a streamlined tool for drone-based applications.

The system addresses the unique challenges presented by drone-acquired data, including variations in altitude, camera angles, and lighting conditions.

## Key Features

*   **High-Accuracy Detection:** Employs a fine-tuned YOLOv8 model for robust object detection.
*   **Custom Dataset Training:** Trained on a specialized dataset reflecting real-world drone imagery scenarios.
*   **Efficient Implementation:** Built with Python, Ultralytics, and OpenCV for optimized performance.
*   **GPU-Accelerated Training:** Model training pipeline utilizes Google Colab and CUDA for speed.
*   **MVP Focus:** Prioritizes core functionality and practical usability over excessive modularity.
*   **Real-time Potential:** Designed with considerations for processing drone video feeds (though specific real-time implementation details may vary).

## Technologies Used

*   **Python 3.10+**
*   **YOLOv8 (Ultralytics)**
*   **OpenCV**
*   **PyTorch**
*   **Label Studio** (for dataset annotation)
*   **Google Colab** (for model training)
*   **PyQt6**


## Tests

See the [Python 3.11 test setup](tests/README.md) to run the suite locally without a GPU or display.

## Desktop GUI

Launch the PyQt6 operator console:

```bash
python main.py
# or override config / weights:
python -m ui.app --config config.yaml --model models/my_model.pt
```

The interface uses a dark low-glare layout with a video-dominant viewport, color-blind-safe class coding (`car`, `ifv`, `person`, `tank`), live per-class and unique-track legend, first-seen track event log, and a telemetry status bar (state, model/device, frame/time, latency, FPS, and CPU/RAM/GPU load coloured by ISA-101 thresholds).

Keyboard shortcuts:

| Key | Action |
| --- | --- |
| `O` | Open video file |
| `C` | Open configured camera |
| `Space` | Play / pause |
| `Left` / `Right` | Step previous / next frame (when paused) |
| `D` | Toggle detection |
| `T` | Toggle SORT tracking |
| `L` | Toggle label chips |
| `S` | Save annotated snapshot to `~/Pictures/diploma-mvp/` |
| `F` | Toggle fullscreen (`Esc` exits fullscreen or dismisses errors) |

## Headless CLI

`core/cli.py` runs detection and tracking without the desktop window or a display.
It accepts an image, a folder of images, a video file or a camera index.
Defaults for the model, confidence, IoU and image size come from `config.yaml`; command-line options override them.

```bash
python -m pip install -r requirements.txt   # or requirements-cli.txt for a headless install without PyQt6

# Image, folder or video; annotated results go to runs/cli
python -m core.cli path/to/frame.jpg
python -m core.cli path/to/frames/
python -m core.cli path/to/clip.mp4 --output runs/cli --save-json

# Tracking with the built-in SORT tracker
python -m core.cli path/to/clip.mp4 --track --save-json runs/cli/tracked.json

# Camera index, stop after 300 frames, no annotated output
python -m core.cli 0 --max-frames 300 --no-save

python -m core.cli --help
```

Options: `--model` (default `models/my_model.pt`), `--conf`, `--iou`, `--imgsz` (default 640), `--device` (default `cpu`),
`--track`, `--output DIR`, `--save-json [PATH]`, `--no-save`, `--max-frames N`, `--config FILE`.
The JSON file contains the detections of every frame and a summary with per-class counts and the average FPS.
Exit codes: 0 on success, 1 on a runtime error, 2 on invalid arguments or a missing model or source.

## Docker

The CPU image runs the headless CLI as a non-root user and includes `models/my_model.pt`.

```bash
docker build -t diploma-mvp:cpu .

# Show the CLI help
docker run --rm diploma-mvp:cpu

# Run on a local video; results are written to ./out
mkdir -p out
docker run --rm -v "$PWD/out:/data/out" -v "$PWD/clip.mp4:/data/clip.mp4:ro" \
  diploma-mvp:cpu /data/clip.mp4 --track --output /data/out --save-json

# Use the second checkpoint (not bundled in the image)
docker run --rm -v "$PWD/models:/app/models:ro" -v "$PWD/out:/data/out" -v "$PWD/clip.mp4:/data/clip.mp4:ro" \
  diploma-mvp:cpu /data/clip.mp4 --model models/yolov8m_custom.pt --output /data/out
```

### Docker Compose

```bash
mkdir -p input out && cp clip.mp4 input/
docker compose build
docker compose run --rm detector /data/in/clip.mp4 --track --output /data/out --save-json
```

Results (annotated video and `detections.json`) appear in `./out`.

## Development

Install the package in editable mode with development tools (exposes the `diploma-detect` CLI entry point):

```bash
make install-dev
diploma-detect --help
```

Common targets:

```bash
make lint          # ruff check + format check
make format        # auto-format and fix lint issues
make typecheck     # mypy on core/
make test          # pytest with coverage (offscreen Qt)
make docker-build  # build the CPU Docker image
```

Pre-commit hooks (ruff, mypy, YAML and whitespace checks):

```bash
pre-commit install
pre-commit run --all-files
```

## License

This project is available under dual licensing terms:
- **Non-Commercial License**: Free for non-commercial use, research, and educational purposes
- **Commercial License**: Required for any commercial use or applications

See [LICENSE.md](LICENSE.md) for detailed terms and conditions.

For commercial licensing inquiries, please contact:
Roman Hrabkov (roman.hrabkov@gmail.com)
