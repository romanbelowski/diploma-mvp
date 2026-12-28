# Changelog

All notable changes to this project are in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.1.0] - 2026-12-28

### Added

- YOLO11m checkpoint `yolo11m_v1.1.0.pt` as an asset of the [v1.1.0 release](https://github.com/romanbelowski/diploma-mvp/releases/tag/v1.1.0), trained with class-balanced multi-source data on a group-stratified, deduplicated split.
- README subsection "Class-balanced YOLO11m checkpoint (v1.1.0)" with stratified validation, VisDrone external and aerial SAR person results, CPU latency, and download instructions for `yolo11m_v1.1.0.pt`.
- README section "Reproducibility check" with the results of a repeated Kaggle v2 training run.
- Dataset template `data.yaml` and training/evaluation wrappers `scripts/train.py` and `scripts/evaluate.py` with the Kaggle v2 defaults.
- ONNX export script `scripts/export_onnx.py`, optional `export` dependencies (`requirements-export.txt` and `pyproject.toml`), and PyTorch vs ONNX Runtime CPU latency and parity benchmarking in `scripts/benchmark.py`.
- Multi-backend tracking in `core/tracking.py` supporting `sort`, `bytetrack` and `botsort` (Ultralytics `BYTETracker` and `BOTSORT` with `sparseOptFlow` GMC driven from the same detector outputs).
- CLI `--tracker {sort,bytetrack,botsort}` option, `tracking.tracker` key in `config.yaml`, tracker metadata in JSON output, and GUI tracker selector with status-bar indicator (`TRACK: SORT` / `BYTE` / `BOTSORT`).
- VisDrone2019-MOT evaluation script `scripts/eval_mot.py` and optional `eval` dependencies (`requirements-eval.txt` and `pyproject.toml`).

### Changed

- BoT-SORT is the default tracker in `config.yaml`, the CLI and the GUI.
- Tracking overlay labels in `core/visualization.py` now show class name, track ID and confidence (for example `ifv #3 0.85`), matching the desktop GUI.

### Fixed

- `scripts/evaluate.py` no longer fails on splits that do not contain all classes, such as the VisDrone set.


## [1.0.0] - 2026-12-27

### Added

- Headless command-line interface (CLI) in `core/cli.py` for images, folders, video files and cameras.
- CPU Docker image that runs the CLI as a non-root user, and a Docker Compose service.
- CI workflow with lint (ruff, mypy), tests on Python 3.11 and 3.12 with coverage, and a Docker build with a smoke test.
- Release workflow that publishes the CPU image to the GitHub Container Registry (GHCR) on version tags.
- Development tooling: `pyproject.toml`, Makefile, pre-commit hooks, ruff and mypy settings, and Dependabot.
- Dark operator layout for the PyQt6 desktop application, with colour-blind-safe class colours, a legend, a track event log, a telemetry status bar and keyboard shortcuts.
- README in ASD-STE100 Simplified Technical English, with thesis background, measured results, dataset description and limitations.

### Changed

- Replaced `models/my_model.pt` with the YOLOv8s model "Kaggle v2", trained on Kaggle.
- Improved inference and tracking speed, and rewrote weak tests.
- Connected tracking, trajectories and threshold sliders in the desktop window, and made the modular window the main entry point.
- Moved the unused YOLOv8m checkpoint `yolov8m_custom.pt` out of the repository. Both checkpoints are assets of this release.
- Replaced the dual non-commercial/commercial license with the GNU AGPL-3.0 license, because the project depends on Ultralytics YOLOv8 (AGPL-3.0).

[1.0.0]: https://github.com/romanbelowski/diploma-mvp/releases/tag/v1.0.0
[1.1.0]: https://github.com/romanbelowski/diploma-mvp/releases/tag/v1.1.0
