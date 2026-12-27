"""
Detection module for object detection using YOLOv8.
Handles model loading, inference, and detection processing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from ultralytics import YOLO

class YOLOv8Detector:
    """YOLOv8 object detector"""
    
    def __init__(self, model_path: str):
        """
        Initialize detector
        
        Args:
            model_path: Path to YOLOv8 model file
        """
        self.model_path = model_path
        self.model = None
        self.classes = {}
        self.load_model()
        
    def load_model(self) -> bool:
        """
        Load YOLOv8 model
        
        Returns:
            Success status
        """
        try:
            self.model = YOLO(self.model_path)
            # Get class names
            self.classes = self.model.names
            return True
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False
            
    def detect(self, frame: np.ndarray, conf: Optional[float] = None,
               iou: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Perform object detection on frame
        
        Args:
            frame: Input frame
            conf: Confidence threshold; the model default is used when omitted
            iou: NMS IoU threshold; the model default is used when omitted
            
        Returns:
            List of detections with bounding boxes and class information
        """
        if self.model is None:
            return []
            
        try:
            # Run inference
            options = {'verbose': False}
            if conf is not None:
                options['conf'] = float(conf)
            if iou is not None:
                options['iou'] = float(iou)
            results = self.model(frame, **options)[0]
            
            # Process results
            detections = []
            for r in results.boxes.data.tolist():
                x1, y1, x2, y2, conf, cls = r
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf,
                    'class_id': int(cls),
                    'class_name': self.classes[int(cls)]
                })
                
            return detections
            
        except Exception as e:
            print(f"Error during detection: {str(e)}")
            return []
            
    def switch_model(self, model_name: str) -> bool:
        """
        Switch to a different model
        
        Args:
            model_name: Name of the model to switch to
            
        Returns:
            Success status
        """
        try:
            # Try to find model in models directory
            model_path = Path(self.model_path).parent / f"{model_name}.pt"
            if not model_path.exists():
                # Try to download model
                model = YOLO(model_name)
                model.save(model_path)
                
            previous = self.model_path, self.model, self.classes
            self.model_path = str(model_path)
            if self.load_model():
                return True
            self.model_path, self.model, self.classes = previous
            return False
            
        except Exception as e:
            print(f"Error switching model: {str(e)}")
            return False
            
    @staticmethod
    def get_available_models(models_dir: Path = Path("models")) -> List[str]:
        """
        Get list of available models
        
        Returns:
            List of model names
        """
        if not models_dir.exists():
            return []
            
        return sorted(f.stem for f in models_dir.glob("*.pt"))
