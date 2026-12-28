# Vehicle Detection in Drone Footage with YOLOv8

[![CI](https://github.com/romanbelowski/diploma-mvp/actions/workflows/ci.yml/badge.svg)](https://github.com/romanbelowski/diploma-mvp/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

This repository contains software that detects and tracks vehicles and persons in drone images and video with a YOLOv8 model.

This README uses the principles of ASD-STE100 Simplified Technical English (STE).

## Contents

- [Overview](#overview)
- [Thesis background](#thesis-background)
- [Detected classes](#detected-classes)
- [Model and results](#model-and-results)
- [Examples](#examples)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Overview

The software loads a trained YOLOv8 model and finds objects in each frame. It can also track the detected objects from frame to frame with three backends: `botsort` (default), `bytetrack` and `sort`. Each tracker gives every tracked object a persistent track ID and trajectory.

You can operate the software in three ways:

- Use the headless command-line interface (CLI) in `core/cli.py`.
- Use the CPU Docker image, which runs the CLI.
- Use the PyQt6 desktop application.

The model detects four classes: `car`, `ifv`, `person` and `tank`.

## Thesis background

I wrote this software for my B.Sc. thesis at Khmelnytskyi National University (KhNU) in 2025. The official Ukrainian title of the thesis is "Програмна система для автоматизованого виявлення та класифікації об'єктів на аерофотознімках у режимі реального часу". The English title on my CV is "Vehicle Detection in Drone Footage with YOLOv8". The university published the thesis in its eLAR repository on 8 June 2025: [eLAR record](https://elar.khmnu.edu.ua/handle/123456789/18509).

**Goal.** The thesis goal is a software system that detects and classifies objects in aerial images in real time. The system uses computer vision methods and deep learning.

**Approach.** The thesis uses these methods:

- convolutional neural networks of the YOLO architecture for object detection.
- the SORT tracking algorithm with a Kalman filter.
- OpenCV for image preprocessing.
- a monolithic architecture with multithreaded data processing.

**Architecture.** The thesis design is a pipeline of five components:

1. The video input module reads frames from files, RTSP streams or USB cameras.
2. The preprocessing module stabilizes the image and corrects contrast, noise and geometry.
3. The detection and classification module finds objects with YOLO and filters them by confidence.
4. The tracking module matches objects between frames, gives each object an ID and builds trajectories.
5. The visualization and user interface module draws the results and lets the user control the system.

Buffered queues connect the components, and each component runs in its own thread. The thesis selects Python, OpenCV, YOLOv8 and Qt as the technology stack. The desktop application uses PyQt6.

**Dataset in the thesis.** I collected the aerial images and annotated them myself in Label Studio 1.9.0. The sources were public Telegram channels with aerial images and drone video. The thesis defines four object categories: main battle tanks, armoured personnel carriers and armoured infantry fighting vehicles, cars, and persons.

This repository is a later version of the thesis software. It adds a headless CLI, a Docker image and continuous integration (CI). The default model in this repository is a later YOLOv8s model. See [Model and results](#model-and-results).

## Detected classes

| Class name | Meaning |
| --- | --- |
| `car` | Car or other light wheeled vehicle |
| `ifv` | Armoured combat vehicle: armoured personnel carrier (APC) or armoured infantry fighting vehicle (AIFV) |
| `person` | Person |
| `tank` | Main battle tank (MBT) |

The model returns these English class names. The vehicle terms follow the NATO terminology and the definitions in the Treaty on Conventional Armed Forces in Europe (CFE Treaty).

## Model and results

The repository contains one model file, `models/my_model.pt`. It is the default model. It is a YOLOv8s model with the name "Kaggle v2". Training ran for 81 epochs at an image size of 1024 px on a Kaggle Tesla T4 GPU.

A second checkpoint, `yolov8m_custom.pt`, is a YOLOv8m model. It is not in the repository. It is an asset of the [v1.0.0 release](https://github.com/romanbelowski/diploma-mvp/releases/tag/v1.0.0), together with `my_model.pt`. To download the second checkpoint into `models/`, use one of these commands:

```bash
gh release download v1.0.0 -p yolov8m_custom.pt -D models

# Alternative without the GitHub CLI:
curl -L -o models/yolov8m_custom.pt https://github.com/romanbelowski/diploma-mvp/releases/download/v1.0.0/yolov8m_custom.pt
```

The default inference image size in `config.yaml` is 640 px. You can change it with the `--imgsz` option of the CLI.

The table shows the measured mAP50 of `models/my_model.pt` on two validation sets:

- **Clean validation split:** 90 images from my own aerial dataset. It contains all four classes.
- **VisDrone external set:** 98 images from the VisDrone2019-DET validation set. It contains only the classes `car` and `person`.

| Inference image size | Clean validation split, mAP50 | VisDrone external set, mAP50 |
| --- | --- | --- |
| 640 px | 0.474 | 0.688 |
| 1024 px | 0.432 | 0.794 |

The table shows the mAP50 for each class on the clean validation split at 640 px:

| Class | mAP50 | Instances in the split |
| --- | --- | --- |
| `car` | 0.191 | 8 |
| `ifv` | 0.685 | 18 |
| `person` | 0.073 | 21 |
| `tank` | 0.947 | 69 |

### Class-balanced YOLO11m checkpoint (v1.1.0)

The [v1.1.0 release](https://github.com/romanbelowski/diploma-mvp/releases/tag/v1.1.0) provides `yolo11m_v1.1.0.pt`, a YOLO11m checkpoint trained with class-balanced multi-source data on a group-stratified, deduplicated split. `models/my_model.pt` (YOLOv8s) remains the default model for fast CPU inference and CI. Use `yolo11m_v1.1.0.pt` for higher-accuracy inference.

I trained `yolo11m_v1.1.0.pt` from `yolo11m.pt` for 50 epochs at an image size of 1024 px on a Kaggle Tesla T4 GPU. The training set has 2926 images:

- 1152 images from class-balanced oversampling of the 629 training images of the group-stratified split of my 778-image aerial dataset.
- 800 curated images from VisDrone2019-DET-train.
- 400 natural-terrain search-and-rescue person images: 200 from HERIDAL (CC BY 4.0, University of Split FESB) and 200 from SARD (University of Rijeka).
- 574 additional aerial vehicle frames.

The stratified validation split has 149 images. I compared this checkpoint with a YOLOv8s reference trained with the Kaggle v2 recipe on the same stratified split (100 epochs, 1014 training images: 629 own images and 385 VisDrone2019-DET-train images).

| Model | Image size | Stratified val, mAP50 | VisDrone external, mAP50 | Mean (val + VisDrone), mAP50 | Aerial SAR person (72 images), mAP50 |
| --- | --- | --- | --- | --- | --- |
| YOLOv8s reference | 640 px | 0.518 | 0.704 | 0.611 | 0.078 |
| YOLO11m v1.1.0 | 640 px | 0.586 | 0.740 | 0.663 | 0.468 |
| YOLOv8s reference | 1024 px | 0.498 | 0.795 | 0.646 | 0.051 |
| YOLO11m v1.1.0 | 1024 px | 0.554 | 0.803 | 0.678 | 0.518 |

On the stratified validation split at 640 px, `yolo11m_v1.1.0.pt` raises mAP50 by 0.068 (from 0.518 to 0.586) and mAP50-95 by 0.033 (from 0.294 to 0.327) relative to the YOLOv8s reference. The mAP50-95 of `yolo11m_v1.1.0.pt` on this split is 0.327 at 640 px and 0.309 at 1024 px.

At 640 px on the stratified validation split, per-class mAP50 rises from 0.438 to 0.628 for `car` and from 0.547 to 0.700 for `ifv`. On the aerial SAR person set, mAP50 rises from 0.078 to 0.468 at 640 px and from 0.051 to 0.518 at 1024 px, about 6 to 10 times the YOLOv8s reference.

The table shows CPU latency measured with `scripts/benchmark.py --skip-pipeline` on an Intel Xeon processor (8 threads) and a 1280x720 frame:

| Model | Role | 640 px, mean latency | 640 px, FPS | 1024 px, mean latency | 1024 px, FPS |
| --- | --- | --- | --- | --- | --- |
| `models/my_model.pt` (YOLOv8s) | Default model for fast CPU inference and CI | 43.2 ms | 23.13 | 120.9 ms | 8.27 |
| `yolo11m_v1.1.0.pt` (YOLO11m) | Higher-accuracy release asset | 126.3 ms | 7.92 | 321.2 ms | 3.11 |

To download `yolo11m_v1.1.0.pt` and check its SHA-256:

```bash
gh release download v1.1.0 -p yolo11m_v1.1.0.pt -D models
# Alternative without the GitHub CLI:
curl -L -o models/yolo11m_v1.1.0.pt https://github.com/romanbelowski/diploma-mvp/releases/download/v1.1.0/yolo11m_v1.1.0.pt

sha256sum models/yolo11m_v1.1.0.pt
# 2340cf223124c118af6eadbfc7f4e86b8490d25220d415f180c63866caedce4a  models/yolo11m_v1.1.0.pt

python -m core.cli path/to/frame.jpg --model models/yolo11m_v1.1.0.pt
```

### ONNX export and CPU benchmark

To export `models/my_model.pt` to ONNX and benchmark PyTorch against ONNX Runtime on the CPU, install the optional export dependencies first:

```bash
python -m pip install -r requirements-export.txt
# or: python -m pip install -e ".[export]"

python scripts/export_onnx.py --model models/my_model.pt --imgsz 640 --output /tmp/my_model_640.onnx
python scripts/benchmark.py --model models/my_model.pt --onnx /tmp/my_model_640.onnx --imgsz 640 --warmup 5 --runs 30 --skip-pipeline
```

The table shows CPU inference latency that I measured on my test machine (Intel(R) Xeon(R) Processor, 8 logical cores, PyTorch `threads=8`, Python 3.13.5, PyTorch 2.16.0+cpu, Ultralytics 8.4.258, ONNX Runtime 1.32.0 CPUExecutionProvider). Each row uses a synthetic 1280x720 frame, `rect=False` so both runtimes process the same square tensor, 5 warmup runs, and 30 timed runs at 640 px (20 timed runs at 1024 px):

| Image size | Runtime | Mean latency (ms) | p95 latency (ms) | FPS |
| --- | --- | --- | --- | --- |
| 640 px | PyTorch CPU | 43.2 | 50.4 | 23.13 |
| 640 px | ONNX Runtime CPU | 48.7 | 66.3 | 20.55 |
| 1024 px | PyTorch CPU | 120.9 | 140.9 | 8.27 |
| 1024 px | ONNX Runtime CPU | 116.2 | 131.2 | 8.60 |

On the example tank image (`docs/images/example_tank_aerorozvidka.jpg`, `rect=False`), PyTorch and ONNX Runtime return the same class (`tank`) with box IoU 1.0000 and confidence difference at most 0.000001 at both 640 px and 1024 px.

### Tracking evaluation

I evaluated the three tracker backends on four sequences from the official VisDrone2019-MOT validation set (`uav0000137_00458_v`, `uav0000182_00000_v`, `uav0000305_00000_v` and `uav0000339_00001_v`, 1,055 frames in total).

To make the comparison fair, I ran `models/my_model.pt` once per frame on CPU (Intel(R) Xeon(R) Processor, 8 logical cores, `imgsz=640`, `conf=0.25`, `iou=0.45`) and cached the detections. Each tracker ran on the same cached detections. BoT-SORT also received each frame for `sparseOptFlow` global motion compensation, with ReID disabled.

VisDrone categories `car` and `van` map to `car` (22,860 ground-truth boxes). Categories `pedestrian` and `people` map to `person` (16,560 ground-truth boxes). Predictions inside VisDrone ignored regions (IoA >= 0.5) are excluded. Matching uses IoU >= 0.5 with `motmetrics`.

Overall results across the four sequences (`car` and `person` combined):

| Tracker | MOTA (%) | IDF1 (%) | IDSW | Precision (%) | Recall (%) | Unique IDs | Avg track len | Tracker FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sort` | 29.20 | 49.33 | 2075 | 67.33 | 66.96 | 3095 | 13.0 | 504.6 |
| `bytetrack` | 36.64 | 52.62 | 595 | 73.93 | 58.92 | 916 | 34.9 | 391.9 |
| `botsort` | 39.89 | 62.36 | 252 | 73.00 | 64.32 | 665 | 53.3 | 63.7 |

Per-class MOTA / IDF1 / IDSW:

| Class | `sort` | `bytetrack` | `botsort` |
| --- | --- | --- | --- |
| `car` | 41.15% / 58.81% / 1160 | 47.06% / 61.27% / 335 | 51.13% / 70.41% / 131 |
| `person` | 12.72% / 34.53% / 915 | 22.25% / 38.08% / 260 | 24.38% / 49.08% / 121 |

BoT-SORT reduces ID switches by 88% relative to SORT on this moving-camera drone footage because global motion compensation aligns tracks across camera motion.

To repeat this evaluation, download `VisDrone2019-MOT-val.zip` from the VisDrone dataset repository, install the optional evaluation dependencies, and run `scripts/eval_mot.py`:

```bash
python -m pip install -r requirements-eval.txt
# or: python -m pip install -e ".[eval]"

python scripts/eval_mot.py \
  --data-root /path/to/VisDrone2019-MOT-val \
  --sequences uav0000137_00458_v uav0000182_00000_v uav0000305_00000_v uav0000339_00001_v \
  --conf 0.25 --imgsz 640 --device cpu \
  --cache /tmp/visdrone_mot_dets.json
```

## Examples

The images show detections of `models/my_model.pt` on drone footage from combat conditions. The images are in the `docs/images` directory.

**Desktop GUI.** The image shows the desktop GUI with a detection on a validation image. Result: `ifv` with confidence 0.85.

![Desktop GUI with detections](docs/images/gui_example.jpg)

Source: 59th Brigade, Unmanned Systems Forces of Ukraine (open source, watermark kept).

**Validation image.** Result: `ifv` with confidence 0.83. The box matches the ground truth with IoU 0.87.

![IFV detected in FPV drone footage](docs/images/example_ifv_59brigade.jpg)

Source: 59th Brigade, Unmanned Systems Forces of Ukraine (open source, watermark kept).

**Training image.** The model saw this image during training. Thus this image does not show generalization. Result: `tank` with confidence 0.85. The box matches the ground truth with IoU 0.92.

![Tank detected in reconnaissance drone footage](docs/images/example_tank_aerorozvidka.jpg)

Source: Aerorozvidka (open source, watermark kept).

All rights to the footage belong to the authors. I use the images only for non-commercial academic demonstration.

## Dataset

I collected and annotated the aerial dataset myself. Later, a cleaning step and a new split prepared the dataset for the model in this repository. The clean split has 688 training images and 90 validation images.

The training set of "Kaggle v2" has 1277 images. It contains the 688 clean training images and 385 images from VisDrone2019-DET. It also contains two extra copies of each clean training image that has `car`, `ifv` or `person`. The VisDrone labels map to the classes `car` and `person`.

The table shows the number of images that contain each class:

| Class | Clean training split (688 images) | Clean validation split (90 images) | VisDrone external set (98 images) |
| --- | --- | --- | --- |
| `car` | 17 | 6 | 94 |
| `ifv` | 64 | 17 | 0 |
| `person` | 32 | 3 | 85 |
| `tank` | 588 | 68 | 0 |

### Training

I trained `models/my_model.pt` from `yolov8s.pt` at an image size of 1024 px with the class order in `data.yaml` (`car`, `ifv`, `person`, `tank`). The Kaggle run used 100 maximum epochs with early-stopping patience 25 and stopped at epoch 81. It used batch size 16, cosine learning-rate decay, `close_mosaic=15`, `seed=42`, and the augmentation values in `scripts/train.py`. All other parameters kept their Ultralytics defaults.

To train or evaluate on your own YOLO-format dataset, put the files in `datasets/drone/` (or set another path in `data.yaml`) and run:

```bash
python scripts/train.py --data data.yaml --device 0
python scripts/evaluate.py --model models/my_model.pt --data data.yaml --imgsz 640
```

### Reproducibility check

I repeated the Kaggle v2 training with `scripts/train.py` on a Kaggle Tesla T4 GPU (ultralytics 8.4.262, the same dataset and the same seed 42). The repeated run stopped at epoch 81, the same epoch as the original run. I then evaluated the new checkpoint on the VisDrone external set.

| Evaluation set | Inference image size | Original Kaggle v2, mAP50 | Repeated run, mAP50 |
| --- | --- | --- | --- |
| Clean validation split | 640 px | 0.474 | 0.474 |
| Clean validation split | 1024 px | 0.432 | 0.432 |
| VisDrone external set | 640 px | 0.688 | 0.688 |
| VisDrone external set | 1024 px | 0.794 | 0.794 |

## Requirements

- Python 3.11 or later.
- A display for the desktop application. The CLI and the tests do not need a display.
- Docker Engine for the Docker image. Docker Compose is optional.
- On Ubuntu 24.04, the Qt and OpenCV libraries from [tests/README.md](tests/README.md).

The default inference device is the CPU. A GPU is optional.

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/romanbelowski/diploma-mvp.git
   cd diploma-mvp
   ```

2. Create a virtual environment and activate it.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies. Select one of these commands.

   ```bash
   python -m pip install -r requirements.txt       # desktop application and CLI
   python -m pip install -r requirements-cli.txt   # CLI only, without PyQt6
   ```

## Usage

### Headless CLI

`core/cli.py` runs detection and tracking without the desktop window or a display. The source can be an image, a folder of images, a video file or a camera index.

`config.yaml` gives the default values for the model, confidence, IoU, image size and tracker (`tracking.tracker`). Command-line options override these values.

```bash
# Image, folder or video. Annotated results go to runs/cli
python -m core.cli path/to/frame.jpg
python -m core.cli path/to/frames/
python -m core.cli path/to/clip.mp4 --output runs/cli --save-json

# Tracking with the default tracker (BoT-SORT), ByteTrack or SORT
python -m core.cli path/to/clip.mp4 --track --save-json runs/cli/tracked.json
python -m core.cli path/to/clip.mp4 --tracker bytetrack --save-json runs/cli/byte.json
python -m core.cli path/to/clip.mp4 --tracker botsort --save-json runs/cli/botsort.json

# Camera index, stop after 300 frames, no annotated output
python -m core.cli 0 --max-frames 300 --no-save

python -m core.cli --help
```

Options:

| Option | Function |
| --- | --- |
| `--model` | Model weights. Default: `models/my_model.pt`. |
| `--conf` | Confidence threshold. Default: from `config.yaml`. |
| `--iou` | IoU threshold for non-maximum suppression. Default: from `config.yaml`. |
| `--imgsz` | Inference image size. Default: 640. |
| `--device` | Inference device, for example `cpu` or `cuda`. Default: `cpu`. |
| `--track` | Track objects across frames using `tracking.tracker` from `config.yaml` (default: `botsort`). |
| `--tracker NAME` | Select tracking backend: `sort`, `bytetrack` or `botsort` (implies `--track`). |
| `--output DIR`, `-o DIR` | Directory for the annotated output. Default: `runs/cli`. |
| `--save-json [PATH]` | Write the detections and a summary to a JSON file. |
| `--no-save` | Do not write annotated images or video. |
| `--max-frames N` | Stop after N frames. |
| `--config FILE` | Use a different YAML configuration file. |

The JSON file contains the detections of each frame. It also contains a summary with the count for each class and the average FPS.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Runtime error |
| 2 | Invalid arguments, or a missing model or source |

### Docker

The CPU image runs the headless CLI as a non-root user. The image contains `models/my_model.pt`.

```bash
docker build -t diploma-mvp:cpu .

# Show the CLI help
docker run --rm diploma-mvp:cpu

# Run on a local video. Results go to ./out
mkdir -p out
docker run --rm -v "$PWD/out:/data/out" -v "$PWD/clip.mp4:/data/clip.mp4:ro" \
  diploma-mvp:cpu /data/clip.mp4 --track --output /data/out --save-json

# Use the second checkpoint (download it first, see Model and results)
gh release download v1.0.0 -p yolov8m_custom.pt -D models
docker run --rm -v "$PWD/models:/app/models:ro" -v "$PWD/out:/data/out" -v "$PWD/clip.mp4:/data/clip.mp4:ro" \
  diploma-mvp:cpu /data/clip.mp4 --model models/yolov8m_custom.pt --output /data/out
```

If your user cannot access the Docker daemon, put `sudo` before the `docker` commands.

#### Docker image from GHCR

The release workflow publishes the CPU image to the GitHub Container Registry (GHCR). You can run it without a local build:

```bash
docker run --rm ghcr.io/romanbelowski/diploma-mvp:cpu --help
```

The image is public only after the repository and the package are public. Until then, the pull needs a login to `ghcr.io`.

#### Docker Compose

`compose.yaml` mounts `./input` as `/data/in` (read-only) and `./out` as `/data/out`.

```bash
mkdir -p input out && cp clip.mp4 input/
docker compose build
docker compose run --rm detector /data/in/clip.mp4 --track --output /data/out --save-json
```

The annotated video and `detections.json` go to `./out`.

### Desktop application

Start the PyQt6 desktop application:

```bash
python main.py
# or override the configuration file or the model:
python -m ui.app --config config.yaml --model models/my_model.pt
```

The application has a dark layout with a large video area. Each class has a colour that is safe for colour-blind users. A legend shows the count for each class and the number of unique tracks. An event log shows each track when it first occurs. A tracker selector next to the `Tracking (T)` toggle switches between `SORT`, `ByteTrack` and `BoT-SORT`, resets active tracks and updates the status bar (`TRACK: SORT`, `TRACK: BYTE`, `TRACK: BOTSORT`). The status bar also shows the state, the model and device, the frame and time, the latency and the FPS. It also shows the CPU, RAM and GPU load. The load values change colour at the ISA-101 thresholds. The [Examples](#examples) section shows the desktop GUI.

Keyboard shortcuts:

| Key | Action |
| --- | --- |
| `O` | Open a video file |
| `C` | Open the configured camera |
| `Space` | Play or pause |
| `Left` / `Right` | Go to the previous or next frame (when paused) |
| `D` | Switch detection on or off |
| `T` | Switch multi-object tracking on or off |
| `L` | Switch the label chips on or off |
| `S` | Save an annotated snapshot to `~/Pictures/diploma-mvp/` |
| `F` | Switch fullscreen on or off |
| `Esc` | Exit fullscreen, or close the error message |

## Project structure

```text
.
├── core/                  Detection, tracking, preprocessing, configuration and CLI
│   └── cli.py             Headless command-line interface
├── ui/                    PyQt6 desktop application and theme
├── main.py                Starts the desktop application
├── models/                my_model.pt (default model)
├── config.yaml            Model, tracking, colour and video settings
├── data.yaml              YOLO dataset template and class order
├── scripts/
│   ├── benchmark.py       Throughput benchmark
│   ├── eval_mot.py        VisDrone2019-MOT tracker evaluation
│   ├── evaluate.py        Validation wrapper
│   ├── export_onnx.py     ONNX export wrapper
│   └── train.py           Training wrapper with Kaggle v2 defaults
├── tests/                 pytest suite and test setup instructions
├── Dockerfile             CPU image for the CLI
├── compose.yaml           Docker Compose service for the CLI
├── Makefile               Development commands
├── requirements-eval.txt  Optional MOT evaluation dependencies
├── requirements-export.txt Optional ONNX export and benchmark dependencies
├── pyproject.toml         Package metadata, dependencies and tool settings
├── .github/workflows/     CI and release workflows
└── CHANGELOG.md           Notable changes for each release
```

## Development

Install the package in editable mode with the development tools. This installation adds the `diploma-detect` command, which runs the same CLI as `python -m core.cli`.

```bash
make install-dev
diploma-detect --help
```

Make targets:

| Command | Function |
| --- | --- |
| `make install` | Install the package in editable mode |
| `make install-dev` | Install the package with the development tools |
| `make lint` | Run `ruff check` and `ruff format --check` |
| `make format` | Format the code and correct lint errors automatically |
| `make typecheck` | Run mypy on `core/` |
| `make test` | Run pytest with coverage and offscreen Qt |
| `make docker-build` | Build the CPU Docker image |
| `make docker-run` | Run the CPU Docker image (`ARGS="--help"` by default) |

Pre-commit hooks run ruff, mypy, and YAML and whitespace checks:

```bash
pre-commit install
pre-commit run --all-files
```

### Tests

The test suite uses the offscreen Qt platform and simulated inputs. It does not need a camera, a display or a GPU. See [tests/README.md](tests/README.md) for the setup steps.

```bash
export QT_QPA_PLATFORM=offscreen
python -m pytest -q --cov=core --cov-report=term-missing
```

### CI

The [CI workflow](.github/workflows/ci.yml) runs on each push and pull request to `main`. It has three jobs:

- `lint` runs ruff and mypy on Python 3.11.
- `test` runs the test suite on Python 3.11 and 3.12.
- `docker` builds the CPU image and runs the CLI on a synthetic video.

## Limitations

- The `person` class is weak on the clean validation split (mAP50 0.073 at 640 px).
- The clean validation split is small. It has 90 images, and only 3 of them contain persons.
- The VisDrone external set measures only the classes `car` and `person`.
- The repository does not contain the dataset. Thus you cannot repeat the training from this repository alone.
- The CLI and the Docker image run on the CPU by default.

## Citation

If you use this software, cite the thesis:

> Hrabkov, R. (2025). *Програмна система для автоматизованого виявлення та класифікації об'єктів на аерофотознімках у режимі реального часу* [Software system for automated detection and classification of objects in aerial images in real time] (B.Sc. thesis, Khmelnytskyi National University). eLAR KhNU. https://elar.khmnu.edu.ua/handle/123456789/18509

## License

This project uses the GNU Affero General Public License v3.0 (AGPL-3.0-only). I selected this license because the project depends on Ultralytics YOLOv8, which uses the AGPL-3.0 license.

See [LICENSE](LICENSE) for the full license text.

Author: [Roman Hrabkov](https://github.com/romanbelowski)
