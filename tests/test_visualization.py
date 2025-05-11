"""
Unit tests for the visualization module.
"""

import pytest
import numpy as np
import cv2

from core.visualization import Visualizer
from tests.test_utils import create_test_image, create_mock_detection, create_mock_track

class TestVisualizer:
    """Tests for the Visualizer class"""
    
    def test_init(self):
        """Test initialization"""
        visualizer = Visualizer()
        
        # Check default colors
        assert "Танк" in visualizer.colors
        assert "БТР/БМП" in visualizer.colors
        assert "Авто" in visualizer.colors
        assert "Людина" in visualizer.colors
        
        # Check default settings
        assert visualizer.show_confidence == True
        assert visualizer.show_trajectory == True
        assert visualizer.trajectory_length > 0
    
    def test_set_class_colors(self):
        """Test setting custom class colors"""
        visualizer = Visualizer()
        
        # Set custom colors
        custom_colors = {
            "Танк": (255, 255, 0),      # Yellow
            "БТР/БМП": (0, 255, 255),   # Cyan
        }
        visualizer.set_class_colors(custom_colors)
        
        # Check that colors were updated
        assert visualizer.colors["Танк"] == (255, 255, 0)
        assert visualizer.colors["БТР/БМП"] == (0, 255, 255)
        
        # Check that other colors are unchanged
        assert visualizer.colors["Авто"] == (0, 255, 255)  # Original color
        assert visualizer.colors["Людина"] == (0, 255, 0)  # Original color
    
    def test_draw_detections(self):
        """Test drawing detections on frame"""
        visualizer = Visualizer()
        
        # Create test image and detections
        test_image = create_test_image()
        detections = [
            {
                'bbox': (100, 100, 200, 200),
                'confidence': 0.9,
                'class_id': 0,
                'class_name': 'Танк'
            },
            {
                'bbox': (300, 300, 400, 400),
                'confidence': 0.8,
                'class_id': 1,
                'class_name': 'БТР/БМП'
            }
        ]
        
        # Draw detections
        result = visualizer.draw_detections(test_image, detections)
        
        # Check that image was modified (no longer all zeros)
        assert not np.all(result == 0)
        
        # Test with filtered classes
        test_image = create_test_image()
        result = visualizer.draw_detections(test_image, detections, enabled_classes=['Танк'])
        
        # Should still be modified
        assert not np.all(result == 0)
    
    def test_draw_tracks(self):
        """Test drawing tracks on frame"""
        visualizer = Visualizer()
        
        # Create test image and tracks
        test_image = create_test_image()
        tracks = [
            {
                'id': 1,
                'bbox': (100, 100, 200, 200),
                'class_name': 'Танк',
                'trajectory': [(150, 150), (151, 151), (152, 152)]
            },
            {
                'id': 2,
                'bbox': (300, 300, 400, 400),
                'class_name': 'БТР/БМП',
                'trajectory': [(350, 350), (351, 351), (352, 352)]
            }
        ]
        
        # Draw tracks
        result = visualizer.draw_tracks(test_image, tracks)
        
        # Check that image was modified
        assert not np.all(result == 0)
        
        # Test with filtered classes
        test_image = create_test_image()
        result = visualizer.draw_tracks(test_image, tracks, enabled_classes=['Танк'])
        
        # Should still be modified
        assert not np.all(result == 0)
    
    def test_draw_stats(self):
        """Test drawing statistics overlay"""
        visualizer = Visualizer()
        
        # Create test image and stats
        test_image = create_test_image()
        stats = {
            'Танк': 5,
            'БТР/БМП': 3,
            'Авто': 10,
            'Людина': 2
        }
        
        # Draw stats
        result = visualizer.draw_stats(test_image, stats)
        
        # Check that image was modified
        assert not np.all(result == 0)
    
    def test_draw_detections_with_confidence(self):
        """Test drawing detections with and without confidence"""
        visualizer = Visualizer()
        
        # Create test image and detection
        test_image = create_test_image()
        detection = create_mock_detection()
        
        # Test with confidence
        visualizer.show_confidence = True
        with_conf = visualizer.draw_detections(test_image.copy(), [detection])
        
        # Test without confidence
        visualizer.show_confidence = False
        without_conf = visualizer.draw_detections(test_image.copy(), [detection])
        
        # Both should be modified
        assert not np.all(with_conf == 0)
        assert not np.all(without_conf == 0)
    
    def test_draw_tracks_with_trajectory(self):
        """Test drawing tracks with and without trajectory"""
        visualizer = Visualizer()
        
        # Create test image and track
        test_image = create_test_image()
        track = create_mock_track()
        
        # Test with trajectory
        visualizer.show_trajectory = True
        with_traj = visualizer.draw_tracks(test_image.copy(), [track])
        
        # Test without trajectory
        visualizer.show_trajectory = False
        without_traj = visualizer.draw_tracks(test_image.copy(), [track])
        
        # Both should be modified
        assert not np.all(with_traj == 0)
        assert not np.all(without_traj == 0)
    
    def test_draw_tracks_empty_trajectory(self):
        """Test drawing tracks with empty trajectory"""
        visualizer = Visualizer()
        
        # Create test image and track with empty trajectory
        test_image = create_test_image()
        track = create_mock_track()
        track['trajectory'] = []
        
        # Draw tracks with trajectory enabled
        visualizer.show_trajectory = True
        result = visualizer.draw_tracks(test_image, [track])
        
        # Should still draw the bounding box
        assert not np.all(result == 0) 