"""Unit tests for the configuration manager."""

import yaml

from core.config import Config


class TestConfig:
    def test_defaults_point_to_thesis_model_and_english_colors(self):
        config = Config()
        assert config.get_model_path() == "models/my_model.pt"
        assert config.get_confidence_threshold() == 0.25
        assert config.get_iou_threshold() == 0.45
        colors = config.get_visualization_config()["colors"]
        assert set(colors.keys()) == {"car", "ifv", "person", "tank"}

    def test_load_config_merges_recursively_without_dropping_siblings(self, tmp_path):
        cfg_file = tmp_path / "partial.yaml"
        cfg_file.write_text(
            yaml.dump({"model": {"confidence_threshold": 0.6}, "tracking": {"max_age": 12}}),
            encoding="utf-8",
        )
        config = Config()
        assert config.load_config(str(cfg_file)) is True
        assert config.get_confidence_threshold() == 0.6
        # Sibling defaults must remain intact
        assert config.get_model_path() == "models/my_model.pt"
        assert config.get_iou_threshold() == 0.45
        assert config.get_tracking_config()["max_age"] == 12
        assert config.get_tracking_config()["min_hits"] == 3

    def test_save_and_reload_round_trip(self, tmp_path):
        cfg_file = tmp_path / "saved.yaml"
        config = Config()
        config.set_model_path("models/custom_model.pt")
        config.set_confidence_threshold(0.75)
        config.set_iou_threshold(0.6)
        config.set_tracking_config({"max_age": 50, "min_hits": 5})
        config.set_visualization_config({"show_trajectory": False})
        config.set_video_config({"source": 1, "width": 1280})

        assert config.save_config(str(cfg_file)) is True

        reloaded = Config(str(cfg_file))
        assert reloaded.get_model_path() == "models/custom_model.pt"
        assert reloaded.get_confidence_threshold() == 0.75
        assert reloaded.get_iou_threshold() == 0.6
        assert reloaded.get_tracking_config()["max_age"] == 50
        assert reloaded.get_visualization_config()["show_trajectory"] is False
        assert reloaded.get_video_config()["width"] == 1280

    def test_failed_load_rejects_missing_and_non_mapping_yaml(self, tmp_path):
        config = Config()
        assert config.load_config(str(tmp_path / "missing.yaml")) is False

        bad_yaml = tmp_path / "list.yaml"
        bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        assert config.load_config(str(bad_yaml)) is False

    def test_save_without_path_returns_false(self):
        config = Config()
        assert config.save_config() is False

    def test_imgsz_getter_and_setter_default_to_640(self):
        config = Config()
        assert config.get_imgsz() == 640
        config.set_imgsz(480)
        assert config.get_imgsz() == 480
