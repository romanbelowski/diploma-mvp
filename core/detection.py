"""
Detection module for object detection using YOLOv8.
Handles model loading, inference, and detection processing.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class YOLOv8Detector:
    """YOLOv8 object detector."""

    def __init__(self, model_path: str, imgsz: int = 640, device: str | None = None):
        """Initialize detector and load model weights.

        Args:
            model_path: Path to the .pt checkpoint.
            imgsz: Default inference image size.
            device: Inference device such as "cpu", "cuda" or "0".
                ``None`` keeps the Ultralytics default (auto-select).
        """
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.device = device
        self.model: YOLO | None = None
        self.classes: dict[int, str] = {}
        self.use_half: bool = False
        self.load_model()

    def load_model(self) -> bool:
        """Load YOLOv8 model and fuse Conv+BN layers for faster inference."""
        try:
            self.model = YOLO(self.model_path)
            self.classes = self.model.names
            self.use_half = bool(torch.cuda.is_available()) and self.device != "cpu"
            if self.device is not None:
                self.model.to(self.device)
            if hasattr(self.model, "fuse"):
                try:
                    self.model.fuse()
                except Exception:
                    logger.debug("Model fuse skipped for %s", self.model_path, exc_info=True)
            return True
        except Exception as e:
            logger.error("Error loading model %s: %s", self.model_path, e)
            return False

    def warmup(self, imgsz: int | None = None) -> None:
        """Run one dummy inference pass to initialize backend kernels."""
        if self.model is None:
            return
        size = int(imgsz or self.imgsz)
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        self.detect(dummy, imgsz=size)

    def detect(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> list[dict[str, Any]]:
        """Perform object detection on a single BGR frame."""
        if self.model is None:
            return []

        try:
            options: dict[str, Any] = {
                "verbose": False,
                "imgsz": int(imgsz if imgsz is not None else self.imgsz),
            }
            if self.use_half:
                options["half"] = True
            if self.device is not None:
                options["device"] = self.device
            if conf is not None:
                options["conf"] = float(conf)
            if iou is not None:
                options["iou"] = float(iou)

            with torch.inference_mode():
                raw_results = self.model(frame, **options)

            first: Any = (
                raw_results[0] if isinstance(raw_results, list) else next(iter(raw_results))
            )
            boxes = first.boxes
            if boxes is None or len(boxes.data) == 0:
                return []
            boxes_data = boxes.data

            detections: list[dict[str, Any]] = []
            for x1, y1, x2, y2, score, cls in boxes_data.tolist():
                cls_id = int(cls)
                detections.append(
                    {
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "confidence": float(score),
                        "class_id": cls_id,
                        "class_name": self.classes[cls_id],
                    }
                )
            return detections

        except Exception as e:
            logger.error("Error during detection: %s", e)
            return []

    def switch_model(self, model_name: str) -> bool:
        """Switch to a different model checkpoint in the same directory."""
        try:
            model_path = Path(self.model_path).parent / f"{model_name}.pt"
            if not model_path.exists():
                model = YOLO(model_name)
                model.save(model_path)

            previous = self.model_path, self.model, self.classes, self.use_half
            self.model_path = str(model_path)
            if self.load_model():
                return True
            self.model_path, self.model, self.classes, self.use_half = previous
            return False

        except Exception as e:
            logger.error("Error switching model %s: %s", model_name, e)
            return False

    @staticmethod
    def get_available_models(models_dir: Path = Path("models")) -> list[str]:
        """Get sorted list of available .pt model stems."""
        if not models_dir.exists():
            return []
        return sorted(f.stem for f in models_dir.glob("*.pt"))
