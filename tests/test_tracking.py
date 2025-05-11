"""
Unit tests for the tracking module.
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock
import os
from pathlib import Path

from core.tracking import Tracker, Track
from tests.test_utils import create_test_image

class TestTrack:
    """Tests for the Track class"""
    
    def test_init(self):
        """Test initialization"""
        # Create mock Kalman filter
        mock_kalman = MagicMock()
        
        # Create track
        track = Track(id=1, kalman=mock_kalman, class_name='Танк')
        
        # Check initialization
        assert track.id == 1
        assert track.kalman == mock_kalman
        assert track.class_name == 'Танк'
        assert track.age == 0
        assert track.hits == 0
        assert track.time_since_update == 0
        assert track.trajectory == []
        
    def test_init_with_params(self):
        """Test initialization with custom parameters"""
        # Create mock Kalman filter
        mock_kalman = MagicMock()
        
        # Create track with custom parameters
        track = Track(
            id=2,
            kalman=mock_kalman,
            class_name='БТР/БМП',
            age=5,
            hits=3,
            time_since_update=1,
            trajectory=[(100, 100), (101, 101)]
        )
        
        # Check initialization
        assert track.id == 2
        assert track.kalman == mock_kalman
        assert track.class_name == 'БТР/БМП'
        assert track.age == 5
        assert track.hits == 3
        assert track.time_since_update == 1
        assert track.trajectory == [(100, 100), (101, 101)]

class TestTracker:
    """Tests for the Tracker class"""
    
    def test_init(self):
        """Test initialization"""
        # Create tracker with default parameters
        tracker = Tracker()
        
        # Check default initialization
        assert tracker.max_age == 30
        assert tracker.min_hits == 3
        assert tracker.iou_threshold == 0.3
        assert tracker.tracks == []
        assert tracker.frame_count == 0
        assert tracker.next_id == 0
        
        # Create tracker with custom parameters
        tracker = Tracker(max_age=50, min_hits=5, iou_threshold=0.5)
        
        # Check custom initialization
        assert tracker.max_age == 50
        assert tracker.min_hits == 5
        assert tracker.iou_threshold == 0.5
    
    def test_create_kalman_filter(self):
        """Test Kalman filter creation"""
        tracker = Tracker()
        
        # Create a Kalman filter
        bbox = (100, 100, 200, 200)  # x1, y1, x2, y2
        kf = tracker._create_kalman_filter(bbox)
        
        # Check Kalman filter
        assert kf.dim_x == 7  # State vector size
        assert kf.dim_z == 4  # Measurement vector size
        
        # Check initial state
        expected_z = tracker._convert_bbox_to_z(bbox)
        assert np.array_equal(kf.x[:4], expected_z)
    
    def test_convert_bbox_to_z(self):
        """Test bounding box to measurement conversion"""
        tracker = Tracker()
        
        # Convert bbox to measurement
        bbox = (100, 100, 200, 200)  # x1, y1, x2, y2
        z = tracker._convert_bbox_to_z(bbox)
        
        # Check conversion
        # x = (x1 + x2) / 2 = 150
        # y = (y1 + y2) / 2 = 150
        # s = width * height = 100 * 100 = 10000
        # r = width / height = 1.0
        expected_z = np.array([150, 150, 10000, 1.0]).reshape((4, 1))
        assert np.array_equal(z, expected_z)
    
    def test_convert_x_to_bbox(self):
        """Test state vector to bounding box conversion"""
        tracker = Tracker()
        
        # Create a state vector
        # x = 150, y = 150, s = 10000, r = 1.0
        x = np.array([150, 150, 10000, 1.0, 0, 0, 0]).reshape((7, 1))
        
        # Convert to bbox
        bbox = tracker._convert_x_to_bbox(x)
        
        # Check conversion
        # For a square with area 10000 and ratio 1, width and height are 100
        # Centered at (150, 150), bbox should be (100, 100, 200, 200)
        expected_bbox = (100., 100., 200., 200.)  # x1, y1, x2, y2
        
        # Using almost equal for floating point comparison
        assert bbox[0] == pytest.approx(expected_bbox[0], 0.1)
        assert bbox[1] == pytest.approx(expected_bbox[1], 0.1)
        assert bbox[2] == pytest.approx(expected_bbox[2], 0.1)
        assert bbox[3] == pytest.approx(expected_bbox[3], 0.1)
    
    def test_iou(self):
        """Test IoU calculation"""
        tracker = Tracker()
        
        # Test perfect overlap
        bbox1 = (100, 100, 200, 200)
        bbox2 = (100, 100, 200, 200)
        iou = tracker._iou(bbox1, bbox2)
        assert iou == 1.0
        
        # Test no overlap
        bbox1 = (100, 100, 200, 200)
        bbox2 = (300, 300, 400, 400)
        iou = tracker._iou(bbox1, bbox2)
        assert iou == 0.0
        
        # Test partial overlap
        # Area of bbox1 = 100 * 100 = 10000
        # Area of bbox2 = 100 * 100 = 10000
        # Intersection area = 50 * 50 = 2500
        # Union area = 10000 + 10000 - 2500 = 17500
        # IoU = 2500 / 17500 = 0.1429
        bbox1 = (100, 100, 200, 200)
        bbox2 = (150, 150, 250, 250)
        iou = tracker._iou(bbox1, bbox2)
        assert pytest.approx(iou, 0.01) == 0.1429
    
    @patch('core.tracking.Tracker._associate_detections_to_tracks')
    def test_update_with_no_detections(self, mock_associate):
        """Test update with no detections"""
        # Configure mock
        mock_associate.return_value = (np.empty((0, 2), dtype=int), [], [])
        
        # Create tracker
        tracker = Tracker()
        
        # Update with no detections
        tracks = tracker.update([])
        
        # Check results
        assert tracks == []
        assert tracker.frame_count == 1
    
    @patch('core.tracking.Tracker._associate_detections_to_tracks')
    def test_update_with_new_detections(self, mock_associate):
        """Test update with new detections"""
        # Create tracker
        tracker = Tracker()
        
        # Mock _associate_detections_to_tracks to return unmatched detections
        mock_associate.return_value = (np.empty((0, 2), dtype=int), [0, 1], [])
        
        # Create detections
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
        
        # Initial update to create tracks
        tracks = tracker.update(detections)
        
        # Should have two tracks but none confirmed yet (hits < min_hits)
        assert len(tracker.tracks) == 2
        assert len(tracks) == 0  # No confirmed tracks yet
        
        # Update multiple times to confirm tracks
        # On each update, simulate hits on both tracks
        for i in range(3):
            # Make all tracks matched
            mock_associate.return_value = (
                np.array([[0, 0], [1, 1]]),  # matched
                [],  # unmatched_dets
                []   # unmatched_trks
            )
            
            # For each track, set up its Kalman filter to be properly updated
            for track in tracker.tracks:
                track.kalman.update = MagicMock()
                track.kalman.x = np.array([150, 150, 10000, 1.0, 0, 0, 0]).reshape((7, 1))
            
            # Update tracker
            tracks = tracker.update(detections)
        
        # Now should have confirmed tracks
        assert len(tracks) == 2
        
        # Check track properties
        assert tracks[0]['id'] == 0
        assert tracks[0]['class_name'] == 'Танк'
        assert len(tracks[0]['trajectory']) > 0
        
        assert tracks[1]['id'] == 1
        assert tracks[1]['class_name'] == 'БТР/БМП'
        assert len(tracks[1]['trajectory']) > 0
    
    def test_track_removal_after_max_age(self):
        """Test track removal after max_age is reached"""
        # Create a tracker with max_age=2
        tracker = Tracker(max_age=2, min_hits=1)
        
        # Create a track manually with time_since_update = 2 (at max_age)
        mock_kalman = MagicMock()
        mock_kalman.x = np.array([150, 150, 10000, 1.0, 0, 0, 0]).reshape((7, 1))
        track = Track(
            id=0,
            kalman=mock_kalman,
            class_name='Танк',
            hits=1,
            time_since_update=2  # This track has already reached max_age (2)
        )
        
        # Add the track to the tracker
        tracker.tracks = [track]
        
        # Verify we can see the track
        assert len(tracker.tracks) == 1
        
        # Set up a stub _associate_detections_to_tracks that never matches anything
        tracker._associate_detections_to_tracks = MagicMock(
            return_value=(np.empty((0, 2), dtype=int), [], [0])
        )
        
        # Run the update method with no detections
        tracks = tracker.update([])
        
        # Since the track had time_since_update = 2 (at max_age) before the update,
        # it should be removed after the update because time_since_update becomes 3 (> max_age)
        assert len(tracker.tracks) == 0
        assert tracks == [] 