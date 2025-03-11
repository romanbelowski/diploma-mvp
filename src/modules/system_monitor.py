"""
System resources monitoring module for the aerial imagery detection system
"""

import psutil

try:
    import GPUtil

    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    print("GPUtil module not found. GPU monitoring will be disabled.")

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not found. CUDA memory monitoring will be disabled.")


class SystemMonitor:
    """Monitors system resources (CPU, RAM, GPU)"""

    def __init__(self):
        """Initialize system monitor"""
        self.gpu_available = GPU_AVAILABLE
        self.torch_available = TORCH_AVAILABLE
        self.gpus = None

        # Initialize GPU info if available
        if self.gpu_available:
            try:
                self.gpus = GPUtil.getGPUs()
                if not self.gpus:
                    self.gpu_available = False
                    print("No GPU devices found.")
            except Exception as e:
                self.gpu_available = False
                print(f"Error initializing GPU monitoring: {e}")

    def get_cpu_usage(self):
        """Get CPU usage in percentage"""
        try:
            return psutil.cpu_percent(interval=0.1)
        except Exception as e:
            print(f"Error getting CPU usage: {e}")
            return 0

    def get_memory_usage(self):
        """Get RAM usage in percentage"""
        try:
            return psutil.virtual_memory().percent
        except Exception as e:
            print(f"Error getting memory usage: {e}")
            return 0

    def get_gpu_usage(self):
        """Get GPU usage in percentage"""
        if not self.gpu_available:
            return 0

        try:
            # Refresh GPU information
            GPUtil.getGPUs()
            # Return usage of the first GPU (usually the main one)
            if self.gpus:
                return self.gpus[0].load * 100
            return 0
        except Exception as e:
            print(f"Error getting GPU usage: {e}")
            return 0

    def get_gpu_memory(self):
        """Get GPU memory usage in percentage"""
        if not self.gpu_available:
            return 0

        try:
            # Refresh GPU information
            GPUtil.getGPUs()
            # Return memory usage of the first GPU
            if self.gpus:
                return self.gpus[0].memoryUtil * 100
            return 0
        except Exception as e:
            print(f"Error getting GPU memory usage: {e}")
            return 0

    def get_cuda_memory(self):
        """Get CUDA memory usage if PyTorch is available"""
        if not self.torch_available or not torch.cuda.is_available():
            return 0

        try:
            # Get current allocated memory
            allocated = torch.cuda.memory_allocated(0)
            # Get maximum allocated memory
            max_allocated = torch.cuda.max_memory_allocated(0)
            # Get total memory
            total = torch.cuda.get_device_properties(0).total_memory

            # Return percentage of allocated memory
            return (allocated / total) * 100
        except Exception as e:
            print(f"Error getting CUDA memory usage: {e}")
            return 0

    def get_all_metrics(self):
        """Get all system metrics"""
        return {
            'cpu': self.get_cpu_usage(),
            'ram': self.get_memory_usage(),
            'gpu': self.get_gpu_usage(),
            'gpu_memory': self.get_gpu_memory(),
            'cuda_memory': self.get_cuda_memory() if self.torch_available else 0
        }