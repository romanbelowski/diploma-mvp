"""
System monitoring module for tracking CPU, RAM, and GPU usage.
"""

import psutil
import GPUtil
from typing import Dict, Any

class SystemMonitor:
    """System resource monitor"""
    
    def __init__(self):
        """Initialize system monitor"""
        self.gpu_available = False
        try:
            GPUtil.getGPUs()
            self.gpu_available = True
        except:
            pass
            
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
        except:
            pass
        return 0.0
        
    def get_gpu_memory_usage(self) -> float:
        """Get GPU memory usage percentage"""
        if not self.gpu_available:
            return 0.0
            
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                return (gpus[0].memoryUsed / gpus[0].memoryTotal) * 100
        except:
            pass
        return 0.0
        
    def get_all_metrics(self) -> Dict[str, float]:
        """Get all system metrics"""
        return {
            'cpu': self.get_cpu_usage(),
            'ram': self.get_ram_usage(),
            'gpu': self.get_gpu_usage(),
            'gpu_memory': self.get_gpu_memory_usage()
        }