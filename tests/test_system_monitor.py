"""
Unit tests for the system monitor module.
"""

import pytest
from unittest.mock import patch, MagicMock

from core.system_monitor import SystemMonitor

class TestSystemMonitor:
    """Tests for the SystemMonitor class."""

    def test_missing_optional_dependency(self):
        with patch("core.system_monitor.GPUtil", None):
            monitor = SystemMonitor()
            assert not monitor.gpu_available
            assert monitor.get_gpu_usage() == 0.0
            assert monitor.get_gpu_memory_usage() == 0.0

    def test_empty_gpu_list(self):
        with patch("core.system_monitor.GPUtil") as gpu:
            gpu.getGPUs.return_value = []
            assert not SystemMonitor().gpu_available
    
    def test_init(self):
        """Test initialization"""
        with patch('core.system_monitor.GPUtil') as mock_gputil:
            # Configure mock
            mock_gputil.getGPUs.return_value = [MagicMock()]
            
            # Create monitor
            monitor = SystemMonitor()
            
            # Check initialization
            assert monitor.gpu_available == True
    
    def test_init_no_gpu(self):
        """Test initialization with no GPU"""
        with patch('core.system_monitor.GPUtil') as mock_gputil:
            # Configure mock to raise exception
            mock_gputil.getGPUs.side_effect = Exception("No GPU")
            
            # Create monitor
            monitor = SystemMonitor()
            
            # Check initialization
            assert monitor.gpu_available == False
    
    @patch('psutil.cpu_percent')
    def test_get_cpu_usage(self, mock_cpu_percent):
        """Test getting CPU usage"""
        # Configure mock
        mock_cpu_percent.return_value = 25.5
        
        # Create monitor
        monitor = SystemMonitor()
        
        # Get CPU usage
        cpu_usage = monitor.get_cpu_usage()
        
        # Check result
        assert cpu_usage == 25.5
        mock_cpu_percent.assert_called_once()
    
    @patch('psutil.virtual_memory')
    def test_get_ram_usage(self, mock_virtual_memory):
        """Test getting RAM usage"""
        # Configure mock
        mock_memory = MagicMock()
        mock_memory.percent = 40.2
        mock_virtual_memory.return_value = mock_memory
        
        # Create monitor
        monitor = SystemMonitor()
        
        # Get RAM usage
        ram_usage = monitor.get_ram_usage()
        
        # Check result
        assert ram_usage == 40.2
        mock_virtual_memory.assert_called_once()
    
    def test_get_gpu_usage_available(self):
        """Test getting GPU usage when available"""
        with patch('core.system_monitor.GPUtil') as mock_gputil:
            # Configure mock
            mock_gpu = MagicMock()
            mock_gpu.load = 0.5  # 50% usage
            mock_gputil.getGPUs.return_value = [mock_gpu]
            
            # Create monitor
            monitor = SystemMonitor()
            monitor.gpu_available = True
            
            # Get GPU usage
            gpu_usage = monitor.get_gpu_usage()
            
            # Check result
            assert gpu_usage == 50.0
            mock_gputil.getGPUs.assert_called()
    
    def test_get_gpu_usage_unavailable(self):
        """Test getting GPU usage when not available"""
        # Create monitor
        monitor = SystemMonitor()
        monitor.gpu_available = False
        
        # Get GPU usage
        gpu_usage = monitor.get_gpu_usage()
        
        # Check result
        assert gpu_usage == 0.0
    
    def test_get_gpu_memory_usage_available(self):
        """Test getting GPU memory usage when available"""
        with patch('core.system_monitor.GPUtil') as mock_gputil:
            # Configure mock
            mock_gpu = MagicMock()
            mock_gpu.memoryUsed = 2000
            mock_gpu.memoryTotal = 8000
            mock_gputil.getGPUs.return_value = [mock_gpu]
            
            # Create monitor
            monitor = SystemMonitor()
            monitor.gpu_available = True
            
            # Get GPU memory usage
            gpu_memory = monitor.get_gpu_memory_usage()
            
            # Check result
            assert gpu_memory == 25.0  # 2000/8000 * 100
            mock_gputil.getGPUs.assert_called()
    
    def test_get_gpu_memory_usage_unavailable(self):
        """Test getting GPU memory usage when not available"""
        # Create monitor
        monitor = SystemMonitor()
        monitor.gpu_available = False
        
        # Get GPU memory usage
        gpu_memory = monitor.get_gpu_memory_usage()
        
        # Check result
        assert gpu_memory == 0.0
    
    def test_get_all_metrics(self):
        """Test getting all metrics"""
        # Create monitor with mocked methods
        monitor = SystemMonitor()
        monitor.get_cpu_usage = MagicMock(return_value=30.0)
        monitor.get_ram_usage = MagicMock(return_value=50.0)
        monitor.get_gpu_usage = MagicMock(return_value=40.0)
        monitor.get_gpu_memory_usage = MagicMock(return_value=60.0)
        
        # Get all metrics
        metrics = monitor.get_all_metrics()
        
        # Check result
        assert metrics == {
            'cpu': 30.0,
            'ram': 50.0,
            'gpu': 40.0,
            'gpu_memory': 60.0
        }
        
        # Check that all methods were called
        monitor.get_cpu_usage.assert_called_once()
        monitor.get_ram_usage.assert_called_once()
        monitor.get_gpu_usage.assert_called_once()
        monitor.get_gpu_memory_usage.assert_called_once()
