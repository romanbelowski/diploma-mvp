"""Unit tests for the system monitor module."""

from unittest.mock import MagicMock, patch

from core.system_monitor import SystemMonitor


class TestSystemMonitor:
    def test_missing_optional_dependency_disables_gpu_metrics(self):
        with patch("core.system_monitor.GPUtil", None):
            monitor = SystemMonitor()
            assert not monitor.gpu_available
            assert monitor.get_gpu_usage() == 0.0
            assert monitor.get_gpu_memory_usage() == 0.0

    def test_empty_gpu_list_disables_gpu_metrics(self):
        with patch("core.system_monitor.GPUtil") as gpu:
            gpu.getGPUs.return_value = []
            monitor = SystemMonitor()
            assert not monitor.gpu_available
            assert monitor.get_gpu_usage() == 0.0

    def test_gpu_probe_exception_falls_back_gracefully(self):
        with patch("core.system_monitor.GPUtil") as gpu:
            gpu.getGPUs.side_effect = RuntimeError("No GPU")
            monitor = SystemMonitor()
            assert not monitor.gpu_available

    @patch("psutil.cpu_percent", return_value=25.5)
    @patch("psutil.virtual_memory")
    def test_get_all_metrics_collects_real_methods_with_gpu(self, mock_vm, mock_cpu):
        mock_vm.return_value = MagicMock(percent=40.2)
        mock_gpu = MagicMock(load=0.5, memoryUsed=2000, memoryTotal=8000)

        with patch("core.system_monitor.GPUtil") as mock_gputil:
            mock_gputil.getGPUs.return_value = [mock_gpu]
            monitor = SystemMonitor()
            assert monitor.gpu_available is True
            metrics = monitor.get_all_metrics()

        assert metrics == {
            "cpu": 25.5,
            "ram": 40.2,
            "gpu": 50.0,
            "gpu_memory": 25.0,
        }
        mock_cpu.assert_called_once()
        mock_vm.assert_called_once()

    @patch("psutil.cpu_percent", return_value=12.0)
    @patch("psutil.virtual_memory")
    def test_get_all_metrics_without_gpu_returns_zero_gpu_values(self, mock_vm, _mock_cpu):
        mock_vm.return_value = MagicMock(percent=33.0)
        with patch("core.system_monitor.GPUtil", None):
            monitor = SystemMonitor()
            metrics = monitor.get_all_metrics()

        assert metrics == {"cpu": 12.0, "ram": 33.0, "gpu": 0.0, "gpu_memory": 0.0}
