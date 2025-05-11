"""
Unit tests for the config module.
"""

import os
import pytest
import tempfile
import yaml
from pathlib import Path

from core.config import Config
from tests.test_utils import get_test_resources_dir, create_test_resources_dir

class TestConfig:
    """Tests for the Config class"""
    
    def test_init_default(self):
        """Test initialization with default configuration"""
        config = Config()
        assert config.config is not None
        assert 'model' in config.config
        assert 'tracking' in config.config
        assert 'visualization' in config.config
        assert 'video' in config.config
        
    def test_load_config(self):
        """Test loading configuration from file"""
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False, mode='w') as f:
            test_config = {
                'model': {
                    'path': 'models/test_model.pt',
                    'confidence_threshold': 0.5
                }
            }
            yaml.dump(test_config, f)
        
        # Load the config file
        config = Config()
        result = config.load_config(f.name)
        
        # Clean up
        os.unlink(f.name)
        
        # Check results
        assert result
        assert config.get_model_path() == 'models/test_model.pt'
        assert config.get_confidence_threshold() == 0.5
        
    def test_save_config(self):
        """Test saving configuration to file"""
        config = Config()
        config.set_model_path('models/custom_model.pt')
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as f:
            result = config.save_config(f.name)
        
        # Load config and verify
        saved_config = Config()
        saved_config.load_config(f.name)
        
        # Clean up
        os.unlink(f.name)
        
        # Check results
        assert result
        assert saved_config.get_model_path() == 'models/custom_model.pt'
        
    def test_get_set_methods(self):
        """Test getter and setter methods"""
        config = Config()
        
        # Test model settings
        config.set_model_path('models/new_model.pt')
        assert config.get_model_path() == 'models/new_model.pt'
        
        config.set_confidence_threshold(0.75)
        assert config.get_confidence_threshold() == 0.75
        
        config.set_iou_threshold(0.6)
        assert config.get_iou_threshold() == 0.6
        
        # Test tracking settings
        tracking_config = {'max_age': 50, 'min_hits': 5}
        config.set_tracking_config(tracking_config)
        assert config.get_tracking_config()['max_age'] == 50
        assert config.get_tracking_config()['min_hits'] == 5
        
        # Test visualization settings
        viz_config = {'show_trajectory': False}
        config.set_visualization_config(viz_config)
        assert config.get_visualization_config()['show_trajectory'] == False
        
        # Test video settings
        video_config = {'source': 1, 'width': 1280}
        config.set_video_config(video_config)
        assert config.get_video_config()['source'] == 1
        assert config.get_video_config()['width'] == 1280
        
    def test_failed_load(self):
        """Test handling of failed config load"""
        config = Config()
        result = config.load_config('nonexistent_file.yaml')
        assert not result
        
    def test_failed_save(self):
        """Test handling of failed config save"""
        config = Config()
        # Try to save without a config path
        config.config_path = None
        result = config.save_config()
        assert not result 