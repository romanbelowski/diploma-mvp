"""
System monitoring module for tracking CPU, RAM, and GPU usage.
"""

import logging
from typing import Dict

import psutil

try:
    import GPUtil
except ImportError:
    GPUtil = None

logger = logging.getLogger(__name__)


class SystemMonitor:
    """System resource monitor"""
    
    def __init__(self):
        """Initialize system monitor"""
        try:
            self.gpu_available = GPUtil is not None and bool(GPUtil.getGPUs())
        except Exception:
            logger.debug("GPU monitoring is unavailable", exc_info=True)
            self.gpu_available = False
            
    def get_cpu_usage(self) -> float:
        """Get CPU usage percentage"""
        return psutil.cpu_percent()
        
    def get_ram_usage(self) -> float:
        """Get RAM usage percentage"""
        return psutil.virtual_memory().percent
        
    def get_gpu_usage(self) -> float:
        """Get GPU usage percentage"""
        if not self.gpu_available:
            return 0.0
            
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                return gpus[0].load * 100
        except Exception:
            logger.debug("Cannot read GPU usage", exc_info=True)
        return 0.0
        
    def get_gpu_memory_usage(self) -> float:
        """Get GPU memory usage percentage"""
        if not self.gpu_available:
            return 0.0
            
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                return (gpus[0].memoryUsed / gpus[0].memoryTotal) * 100
        except Exception:
            logger.debug("Cannot read GPU memory usage", exc_info=True)
        return 0.0
        
    def get_all_metrics(self) -> Dict[str, float]:
        """Get all system metrics"""
        return {
            'cpu': self.get_cpu_usage(),
            'ram': self.get_ram_usage(),
            'gpu': self.get_gpu_usage(),
            'gpu_memory': self.get_gpu_memory_usage()
        }
