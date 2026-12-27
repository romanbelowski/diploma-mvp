"""
Configuration module for managing settings and model paths.
Handles loading and saving configuration, model paths, and default settings.
"""

import logging
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class Config:
    """Configuration manager"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_default_config()
        
        if config_path:
            self.load_config(config_path)
            
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration"""
        return {
            'model': {
                'path': 'models/my_model.pt',
                'confidence_threshold': 0.25,
                'iou_threshold': 0.45,
                'imgsz': 640
            },
            'tracking': {
                'max_age': 30,
                'min_hits': 3,
                'iou_threshold': 0.3
            },
            'visualization': {
                'show_confidence': True,
                'show_trajectory': True,
                'trajectory_length': 30,
                'colors': {
                    'tank': [0, 0, 255],      # Red
                    'ifv': [255, 0, 0],   # Blue
                    'car': [0, 255, 255],    # Yellow
                    'person': [0, 255, 0]     # Green
                }
            },
            'video': {
                'source': 0,  # Default to camera
                'width': 640,
                'height': 480,
                'fps': 30
            }
        }
        
    def load_config(self, config_path: str) -> bool:
        """
        Load configuration from file
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Success status
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                loaded_config = yaml.safe_load(f)
                
            if not isinstance(loaded_config, dict):
                raise ValueError("Expected a mapping at the root of the YAML document")
            self._update_config(self.config, loaded_config)
            self.config_path = config_path
            return True
            
        except (OSError, ValueError, yaml.YAMLError) as exc:
            logger.error("Error loading configuration %s: %s", config_path, exc)
            return False
            
    def save_config(self, config_path: Optional[str] = None) -> bool:
        """
        Save configuration to file
        
        Args:
            config_path: Path to save configuration (uses current path if None)
            
        Returns:
            Success status
        """
        if config_path is None:
            config_path = self.config_path
            
        if config_path is None:
            return False
            
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False)
            return True
            
        except (OSError, ValueError, yaml.YAMLError) as exc:
            logger.error("Error saving configuration %s: %s", config_path, exc)
            return False
            
    def _update_config(self, target: Dict[str, Any], source: Dict[str, Any]):
        """Recursively update configuration dictionary"""
        for key, value in source.items():
            if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                self._update_config(target[key], value)
            else:
                target[key] = value
                
    def get_model_path(self) -> str:
        """Get model path"""
        return self.config['model']['path']
        
    def get_confidence_threshold(self) -> float:
        """Get confidence threshold"""
        return self.config['model']['confidence_threshold']
        
    def get_iou_threshold(self) -> float:
        """Get IoU threshold"""
        return self.config['model']['iou_threshold']

    def get_imgsz(self) -> int:
        """Get inference image size"""
        return int(self.config['model'].get('imgsz', 640))
        
    def get_tracking_config(self) -> Dict[str, Any]:
        """Get tracking configuration"""
        return self.config['tracking']
        
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration"""
        return self.config['visualization']
        
    def get_video_config(self) -> Dict[str, Any]:
        """Get video configuration"""
        return self.config['video']
        
    def set_model_path(self, path: str):
        """Set model path"""
        self.config['model']['path'] = path
        
    def set_confidence_threshold(self, threshold: float):
        """Set confidence threshold"""
        self.config['model']['confidence_threshold'] = threshold
        
    def set_iou_threshold(self, threshold: float):
        """Set IoU threshold"""
        self.config['model']['iou_threshold'] = threshold

    def set_imgsz(self, imgsz: int) -> None:
        """Set inference image size"""
        self.config['model']['imgsz'] = int(imgsz)
        
    def set_tracking_config(self, config: Dict[str, Any]):
        """Set tracking configuration"""
        self._update_config(self.config['tracking'], config)
        
    def set_visualization_config(self, config: Dict[str, Any]):
        """Set visualization configuration"""
        self._update_config(self.config['visualization'], config)
        
    def set_video_config(self, config: Dict[str, Any]):
        """Set video configuration"""
        self._update_config(self.config['video'], config)
