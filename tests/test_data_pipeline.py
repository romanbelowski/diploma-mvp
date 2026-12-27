"""
Unit tests for the data pipeline module.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock
import os
from pathlib import Path

from core.data_pipeline import VideoSource
from tests.test_utils import create_test_image, create_test_resources_dir

class TestVideoSource:
    """Tests for the VideoSource class"""
    
    @pytest.fixture
    def mock_cap(self):
        """Create a mock video capture object"""
        mock = MagicMock()
        mock.isOpened.return_value = True
        mock.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 100,
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_POS_FRAMES: 0
        }.get(prop, 0)
        return mock
    
    @patch('cv2.VideoCapture')
    def test_init(self, mock_video_capture):
        """Test initialization"""
        # Test with default source (camera 0)
        source = VideoSource()
        assert source.source == 0
        assert source.cap is None
        
        # Test with custom source
        source = VideoSource('test_video.mp4')
        assert source.source == 'test_video.mp4'
        assert source.cap is None
    
    @patch('cv2.VideoCapture')
    def test_open_camera(self, mock_video_capture, mock_cap):
        """Test opening a camera source"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open camera
        source = VideoSource(0)
        result = source.open()
        
        # Check results
        assert result == True
        assert source.cap is not None
        mock_video_capture.assert_called_once_with(0)
        assert source.total_frames == 0  # Camera has no frame count
        
    @patch('cv2.VideoCapture')
    def test_open_video_file(self, mock_video_capture, mock_cap):
        """Test opening a video file"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open video file
        source = VideoSource('test_video.mp4')
        result = source.open()
        
        # Check results
        assert result == True
        assert source.cap is not None
        mock_video_capture.assert_called_once_with('test_video.mp4')
        assert source.total_frames == 100  # From mock CAP_PROP_FRAME_COUNT
    
    @patch('cv2.VideoCapture')
    def test_open_failure(self, mock_video_capture):
        """Test handling of failed open"""
        # Configure mock to fail
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        # Attempt to open
        source = VideoSource('nonexistent.mp4')
        result = source.open()
        
        # Check results
        assert result == False
    
    @patch('cv2.VideoCapture')
    def test_close(self, mock_video_capture, mock_cap):
        """Test closing video source"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open and close
        source = VideoSource()
        source.open()
        source.close()
        
        # Check results
        mock_cap.release.assert_called_once()
        assert source.cap is None
    
    @patch('cv2.VideoCapture')
    def test_read(self, mock_video_capture, mock_cap):
        """Test reading frames"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Configure read to return a test frame
        test_frame = create_test_image()
        mock_cap.read.return_value = (True, test_frame)
        
        # Open and read
        source = VideoSource()
        source.open()
        ret, frame = source.read()
        
        # Check results
        assert ret == True
        assert np.array_equal(frame, test_frame)
        assert source.current_frame == 1
        assert source.frame_count == 1
    
    @patch('cv2.VideoCapture')
    def test_read_no_cap(self, mock_video_capture):
        """Test reading without opening first"""
        source = VideoSource()
        ret, frame = source.read()
        
        # Should return False and None
        assert ret == False
        assert frame is None
    
    @patch('cv2.VideoCapture')
    @patch('os.path.isfile')
    def test_read_end_of_file(self, mock_isfile, mock_video_capture, mock_cap):
        """Test reading at end of file"""
        # Configure mocks
        mock_video_capture.return_value = mock_cap
        mock_isfile.return_value = True
        
        # Configure read to return False (end of file), then True on second call
        test_frame = create_test_image()
        mock_cap.read.side_effect = [(False, None), (True, test_frame)]
        
        # Open and read
        source = VideoSource('test_video.mp4')
        source.open()
        ret, frame = source.read()
        
        # For a file, should rewind and try again
        mock_cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 0)
        assert ret == True
        assert frame is not None
    
    @patch('cv2.VideoCapture')
    def test_seek(self, mock_video_capture, mock_cap):
        """Test seeking to a specific frame"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open and seek
        source = VideoSource('test_video.mp4')
        source.open()
        result = source.seek(50)
        
        # Check results
        assert result == True
        mock_cap.set.assert_called_with(cv2.CAP_PROP_POS_FRAMES, 50)
        assert source.current_frame == 50
    
    @patch('cv2.VideoCapture')
    def test_seek_invalid(self, mock_video_capture, mock_cap):
        """Test seeking to an invalid frame number"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open and seek to invalid frame (beyond end)
        source = VideoSource('test_video.mp4')
        source.open()
        result = source.seek(200)  # Beyond total_frames
        
        # Check results
        assert result == False
        
    @patch('cv2.VideoCapture')
    def test_get_frame(self, mock_video_capture, mock_cap):
        """Test getting current frame without advancing"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Configure read to return a test frame
        test_frame = create_test_image()
        mock_cap.read.return_value = (True, test_frame)
        
        # Open and get frame
        source = VideoSource()
        source.open()
        frame = source.get_frame()
        
        # Check results
        assert np.array_equal(frame, test_frame)
        
        # Position should be preserved
        mock_cap.get.assert_called_with(cv2.CAP_PROP_POS_FRAMES)
        mock_cap.set.assert_called_once()
    
    @patch('cv2.VideoCapture')
    def test_get_properties(self, mock_video_capture, mock_cap):
        """Test getting video properties"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Open and get properties
        source = VideoSource('test_video.mp4')
        source.open()
        props = source.get_properties()
        
        # Check results
        assert props['width'] == 640
        assert props['height'] == 480
        assert props['fps'] == 30
        assert props['total_frames'] == 100
        assert props['current_frame'] == 0
    
    @patch('cv2.VideoCapture')
    def test_iterator(self, mock_video_capture, mock_cap):
        """Test iteration interface"""
        # Configure mock
        mock_video_capture.return_value = mock_cap
        
        # Configure read to return test frames then end
        test_frame = create_test_image()
        mock_cap.read.side_effect = [
            (True, test_frame.copy()),
            (True, test_frame.copy()),
            (False, None)
        ]
        
        # Open and iterate
        source = VideoSource()
        source.open()
        
        frames = []
        for frame in source:
            frames.append(frame)
        
        # Should have 2 frames
        assert len(frames) == 2 

def test_real_video_file_read_seek_and_properties(tmp_path):
    """Exercise VideoSource against an actual OpenCV-written video file."""
    video_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    for i in range(5):
        frame = np.full((48, 64, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    source = VideoSource(str(video_path))
    assert source.open() is True
    props = source.get_properties()
    assert props["width"] == 64
    assert props["height"] == 48
    assert props["total_frames"] == 5

    ret, frame0 = source.read()
    assert ret is True
    assert frame0.shape == (48, 64, 3)

    assert source.seek(3) is True
    assert source.seek(99) is False
    ret, frame3 = source.read()
    assert ret is True
    # Frame 3 was written with intensity 120 (allow JPEG compression tolerance)
    assert abs(float(frame3.mean()) - 120.0) < 10.0

    source.close()
    assert source.cap is None
