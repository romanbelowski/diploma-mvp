"""Tests for the headless CLI. All media is generated in tmp_path; the model is mocked."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import cli

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = PROJECT_ROOT / "models" / "my_model.pt"
CLASSES = {0: "car", 1: "ifv", 2: "person", 3: "tank"}


class FakeDetector:
    """Stand-in for YOLOv8Detector that returns fixed detections and records its options."""

    instances = []

    def __init__(self, model_path, imgsz=640, device=None):
        self.model_path = model_path
        self.imgsz = imgsz
        self.device = device
        self.model = object()
        self.classes = dict(CLASSES)
        self.calls = []
        FakeDetector.instances.append(self)

    def detect(self, frame, conf=None, iou=None, imgsz=None):
        self.calls.append({"conf": conf, "iou": iou, "imgsz": imgsz})
        shift = 2.0 * len(self.calls)  # move boxes slightly so the tracker can follow them
        return [
            {
                "bbox": (10 + shift, 10, 60 + shift, 60),
                "confidence": 0.9,
                "class_id": 0,
                "class_name": "car",
            },
            {
                "bbox": (100, 100 + shift, 140, 180 + shift),
                "confidence": 0.8,
                "class_id": 2,
                "class_name": "person",
            },
        ]


@pytest.fixture
def fake_detector(monkeypatch):
    FakeDetector.instances = []
    monkeypatch.setattr(cli, "YOLOv8Detector", FakeDetector)
    return FakeDetector


def make_image(path: Path, width=160, height=120) -> Path:
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (60, 60), (200, 200, 200), -1)
    assert cv2.imwrite(str(path), image)
    return path


def make_video(path: Path, frames=8, width=160, height=120, fps=10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), 60, dtype=np.uint8)
        cv2.rectangle(frame, (10 + 2 * i, 10), (60 + 2 * i, 60), (220, 220, 220), -1)
        writer.write(frame)
    writer.release()
    return path


# --- argument parsing -------------------------------------------------------


def test_parser_defaults():
    args = cli.build_parser().parse_args(["clip.mp4"])
    assert args.source == "clip.mp4"
    assert args.model is None  # resolved from config later
    assert args.conf is None and args.iou is None and args.imgsz is None
    assert args.device == "cpu"
    assert args.track is False
    assert args.no_save is False
    assert args.save_json is None
    assert args.max_frames is None
    assert args.output == "runs/cli"


def test_parser_all_options():
    args = cli.build_parser().parse_args(
        [
            "--source",
            "clip.mp4",
            "--model",
            "m.pt",
            "--conf",
            "0.4",
            "--iou",
            "0.5",
            "--imgsz",
            "1024",
            "--device",
            "cuda",
            "--track",
            "--output",
            "out",
            "--save-json",
            "out/d.json",
            "--no-save",
            "--max-frames",
            "5",
        ]
    )
    assert args.source_opt == "clip.mp4"
    assert (args.model, args.conf, args.iou, args.imgsz, args.device) == (
        "m.pt",
        0.4,
        0.5,
        1024,
        "cuda",
    )
    assert args.track and args.no_save
    assert args.output == "out"
    assert args.save_json == "out/d.json"
    assert args.max_frames == 5


def test_save_json_without_path_uses_default_location():
    args = cli.build_parser().parse_args(["a.jpg", "--save-json"])
    assert args.save_json == ""


def test_config_defaults_and_cli_overrides(tmp_path):
    model = tmp_path / "weights.pt"
    model.touch()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model:\n  path: {model}\n  confidence_threshold: 0.6\n"
        "  iou_threshold: 0.7\n  imgsz: 320\n"
    )
    parser = cli.build_parser()
    settings = cli.load_settings(parser.parse_args(["x", "--config", str(config)]))
    assert settings["model"] == model
    assert (settings["conf"], settings["iou"], settings["imgsz"]) == (0.6, 0.7, 320)

    settings = cli.load_settings(
        parser.parse_args(["x", "--config", str(config), "--conf", "0.3", "--imgsz", "640"])
    )
    assert (settings["conf"], settings["iou"], settings["imgsz"]) == (0.3, 0.7, 640)


def test_repo_config_points_to_default_model():
    settings = cli.load_settings(cli.build_parser().parse_args(["x"]))
    assert settings["model"].name == "my_model.pt"
    assert settings["model"].is_file()


# --- source-type detection --------------------------------------------------


def test_detect_source_types(tmp_path):
    image = make_image(tmp_path / "frame.PNG")
    video = tmp_path / "clip.mp4"
    video.touch()
    assert cli.detect_source_type("0").kind == "camera"
    assert cli.detect_source_type("0").value == 0
    assert cli.detect_source_type(str(tmp_path)).kind == "folder"
    assert cli.detect_source_type(str(image)).kind == "image"
    assert cli.detect_source_type(str(video)).kind == "video"


def test_detect_source_errors(tmp_path):
    with pytest.raises(cli.CliError, match="not found"):
        cli.detect_source_type(str(tmp_path / "missing.jpg"))
    other = tmp_path / "notes.txt"
    other.write_text("x")
    with pytest.raises(cli.CliError, match="Unsupported source type"):
        cli.detect_source_type(str(other))


# --- end-to-end runs with a mocked model ------------------------------------


def test_image_json_output_structure(tmp_path, fake_detector):
    image = make_image(tmp_path / "frame.jpg")
    out = tmp_path / "out"
    code = cli.main([str(image), "--output", str(out), "--save-json"])
    assert code == 0

    assert (out / "frame_detected.jpg").is_file()
    data = json.loads((out / "detections.json").read_text())
    assert data["source_type"] == "image"
    assert data["classes"] == ["car", "ifv", "person", "tank"]
    assert data["settings"]["tracking"] is False
    assert len(data["frames"]) == 1
    frame = data["frames"][0]
    assert frame["frame"] == 0 and frame["file"] == "frame.jpg"
    assert frame["counts"] == {"car": 1, "ifv": 0, "person": 1, "tank": 0}
    det = frame["detections"][0]
    assert set(det) == {"class_name", "confidence", "bbox", "class_id"}
    assert len(det["bbox"]) == 4
    summary = data["summary"]
    assert summary["frames"] == 1
    assert summary["detections"] == 2
    assert summary["per_class"] == {"car": 1, "ifv": 0, "person": 1, "tank": 0}
    assert summary["fps"] > 0


def test_video_with_tracking_json_and_max_frames(tmp_path, fake_detector):
    video = make_video(tmp_path / "clip.mp4", frames=8)
    out = tmp_path / "out"
    json_path = tmp_path / "result.json"
    code = cli.main(
        [
            str(video),
            "--track",
            "--max-frames",
            "5",
            "--output",
            str(out),
            "--save-json",
            str(json_path),
        ]
    )
    assert code == 0

    data = json.loads(json_path.read_text())
    assert data["source_type"] == "video"
    assert data["settings"]["tracking"] is True
    assert len(data["frames"]) == 5
    assert [f["frame"] for f in data["frames"]] == [0, 1, 2, 3, 4]
    tracked = [d for f in data["frames"] for d in f["detections"]]
    assert tracked and all("track_id" in d for d in tracked)
    assert "unique_tracks" in data["summary"]

    cap = cv2.VideoCapture(str(out / "clip_detected.mp4"))
    assert cap.isOpened()
    written = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert written == 5


def test_folder_and_no_save(tmp_path, fake_detector):
    folder = tmp_path / "images"
    folder.mkdir()
    for name in ("b.jpg", "a.png", "c.jpeg"):
        make_image(folder / name)
    (folder / "readme.txt").write_text("ignored")
    out = tmp_path / "out"
    code = cli.main([str(folder), "--output", str(out), "--no-save", "--save-json"])
    assert code == 0
    assert not list(out.glob("*_detected.*"))
    data = json.loads((out / "detections.json").read_text())
    assert data["source_type"] == "folder"
    assert [f["file"] for f in data["frames"]] == ["a.png", "b.jpg", "c.jpeg"]


def test_cli_thresholds_reach_detector(tmp_path, fake_detector):
    image = make_image(tmp_path / "frame.jpg")
    code = cli.main(
        [
            str(image),
            "--conf",
            "0.5",
            "--iou",
            "0.6",
            "--imgsz",
            "320",
            "--device",
            "cpu",
            "--no-save",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    detector = fake_detector.instances[-1]
    assert detector.device == "cpu"
    assert detector.calls == [{"conf": 0.5, "iou": 0.6, "imgsz": 320}]
    assert not (tmp_path / "out").exists()


# --- errors -----------------------------------------------------------------


def test_missing_model_returns_error(tmp_path, fake_detector, caplog):
    image = make_image(tmp_path / "frame.jpg")
    code = cli.main([str(image), "--model", str(tmp_path / "missing.pt"), "--no-save"])
    assert code == cli.EXIT_USAGE_ERROR
    assert "Model file not found" in caplog.text
    assert fake_detector.instances == []


def test_missing_source_returns_error(tmp_path, fake_detector, caplog):
    code = cli.main([str(tmp_path / "missing.mp4"), "--no-save"])
    assert code == cli.EXIT_USAGE_ERROR
    assert "Source not found" in caplog.text


def test_no_source_returns_error(fake_detector, caplog):
    assert cli.main(["--no-save"]) == cli.EXIT_USAGE_ERROR
    assert "No source given" in caplog.text


def test_invalid_threshold_returns_error(tmp_path, fake_detector, caplog):
    image = make_image(tmp_path / "frame.jpg")
    assert cli.main([str(image), "--conf", "1.5", "--no-save"]) == cli.EXIT_USAGE_ERROR
    assert "--conf" in caplog.text


# --- no GUI dependency ------------------------------------------------------


def test_cli_does_not_import_qt():
    code = (
        "import sys; import core.cli; "
        "qt = [m for m in sys.modules if m.startswith(('PyQt5', 'PyQt6', 'PySide'))]; "
        "print(qt); sys.exit(1 if qt or 'ui' in sys.modules or 'ui.app' in sys.modules else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cli_module_runs_as_script():
    result = subprocess.run(
        [sys.executable, "-m", "core.cli", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--save-json" in result.stdout


# --- optional real-model smoke test -----------------------------------------


@pytest.mark.skipif(not REAL_MODEL.is_file(), reason="models/my_model.pt not available")
def test_real_model_on_synthetic_frame():
    from core.detection import YOLOv8Detector

    detector = YOLOv8Detector(str(REAL_MODEL), device="cpu")
    assert detector.model is not None
    frame = np.full((480, 640, 3), 114, dtype=np.uint8)
    detections = detector.detect(frame, conf=0.25, iou=0.45, imgsz=640)
    assert isinstance(detections, list)
    assert sorted(detector.classes.values()) == ["car", "ifv", "person", "tank"]


@pytest.mark.parametrize("backend", ["sort", "bytetrack", "botsort"])
def test_cli_tracker_flag_implies_tracking_and_records_backend(tmp_path, fake_detector, backend):
    video = make_video(tmp_path / "clip.mp4", frames=4)
    out = tmp_path / "out"
    json_out = out / "detections.json"

    code = cli.main(
        [
            str(video),
            "--tracker",
            backend,
            "--no-save",
            "--save-json",
            str(json_out),
            "-q",
        ]
    )
    assert code == cli.EXIT_OK
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["settings"]["tracking"] is True
    assert data["settings"]["tracker"] == backend
    assert data["summary"]["frames"] == 4
    assert "unique_tracks" in data["summary"]
    assert all("track_id" in d for frame in data["frames"] for d in frame["detections"])


def test_cli_uses_tracker_from_config_file(tmp_path, fake_detector):
    cfg = tmp_path / "custom.yaml"
    cfg.write_text(
        "model:\n  path: models/my_model.pt\ntracking:\n  tracker: bytetrack\n",
        encoding="utf-8",
    )
    video = make_video(tmp_path / "clip.mp4", frames=3)
    json_out = tmp_path / "out.json"

    code = cli.main(
        [
            str(video),
            "--config",
            str(cfg),
            "--track",
            "--no-save",
            "--save-json",
            str(json_out),
            "-q",
        ]
    )
    assert code == cli.EXIT_OK
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["settings"]["tracking"] is True
    assert data["settings"]["tracker"] == "bytetrack"


def test_cli_rejects_invalid_tracker_in_config(tmp_path, fake_detector, caplog):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "model:\n  path: models/my_model.pt\ntracking:\n  tracker: bogus\n",
        encoding="utf-8",
    )
    image = make_image(tmp_path / "frame.jpg")
    code = cli.main([str(image), "--config", str(cfg), "--no-save"])
    assert code == cli.EXIT_USAGE_ERROR
    assert "Unsupported tracker" in caplog.text
