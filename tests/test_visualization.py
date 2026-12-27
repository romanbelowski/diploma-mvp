"""Behavioral tests for the visualization module."""

import numpy as np

from core.visualization import Visualizer
from tests.test_utils import create_mock_detection, create_mock_track, create_test_image


class TestVisualizer:
    def test_default_colors_use_english_model_classes(self):
        vis = Visualizer()
        for cls_name in ("car", "ifv", "person", "tank"):
            assert cls_name in vis.colors
        assert vis.show_confidence is True
        assert vis.show_trajectory is True
        assert vis.trajectory_length > 0

    def test_set_class_colors_updates_only_specified_classes(self):
        vis = Visualizer()
        original_car = vis.colors["car"]
        vis.set_class_colors({"tank": (10, 20, 30)})
        assert vis.colors["tank"] == (10, 20, 30)
        assert vis.colors["car"] == original_car

    def test_draw_detections_uses_class_color_and_filters_classes(self):
        vis = Visualizer()
        detections = [
            {"bbox": (20, 40, 120, 140), "confidence": 0.9, "class_id": 3, "class_name": "tank"},
            {"bbox": (300, 200, 400, 300), "confidence": 0.8, "class_id": 0, "class_name": "car"},
        ]

        all_drawn = vis.draw_detections(create_test_image(), detections)
        # Border pixel of tank box has tank color; border pixel of car box has car color
        assert tuple(int(c) for c in all_drawn[40, 20]) == vis.colors["tank"]
        assert tuple(int(c) for c in all_drawn[200, 300]) == vis.colors["car"]

        # Filtering to only "tank" must leave the "car" region untouched (all zeros)
        filtered = vis.draw_detections(create_test_image(), detections, enabled_classes=["tank"])
        assert tuple(int(c) for c in filtered[40, 20]) == vis.colors["tank"]
        assert np.all(filtered[180:320, 280:420] == 0)

    def test_show_confidence_changes_rendered_label(self):
        vis = Visualizer()
        det = create_mock_detection("tank")

        vis.show_confidence = True
        with_conf = vis.draw_detections(create_test_image(), [det])

        vis.show_confidence = False
        without_conf = vis.draw_detections(create_test_image(), [det])

        assert not np.array_equal(with_conf, without_conf)
        assert np.count_nonzero(with_conf) > np.count_nonzero(without_conf)

    def test_draw_tracks_toggles_trajectory_and_filters_classes(self):
        vis = Visualizer()
        track_a = {
            "id": 1,
            "bbox": (100, 100, 200, 200),
            "class_name": "tank",
            "trajectory": [(50, 50), (80, 80), (150, 150)],
        }
        track_b = {
            "id": 2,
            "bbox": (350, 250, 450, 350),
            "class_name": "person",
            "trajectory": [(300, 200), (400, 300)],
        }

        vis.show_trajectory = True
        with_traj = vis.draw_tracks(create_test_image(), [track_a])

        vis.show_trajectory = False
        without_traj = vis.draw_tracks(create_test_image(), [track_a])

        # Point (50, 50) is outside the box and on the trajectory line
        assert tuple(int(c) for c in with_traj[50, 50]) == vis.colors["tank"]
        assert tuple(int(c) for c in without_traj[50, 50]) == (0, 0, 0)
        assert not np.array_equal(with_traj, without_traj)

        # Class filter omits track_b completely
        filtered = vis.draw_tracks(
            create_test_image(), [track_a, track_b], enabled_classes=["tank"]
        )
        assert np.all(filtered[230:370, 330:470] == 0)

    def test_draw_tracks_respects_trajectory_length(self):
        vis = Visualizer()
        vis.show_trajectory = True
        vis.trajectory_length = 2
        track = {
            "id": 7,
            "bbox": (200, 200, 260, 260),
            "class_name": "car",
            "trajectory": [(20, 20), (100, 100), (220, 220), (230, 230)],
        }
        frame = vis.draw_tracks(create_test_image(), [track])
        # Oldest point (20, 20) must be truncated away
        assert tuple(int(c) for c in frame[20, 20]) == (0, 0, 0)

    def test_draw_tracks_empty_trajectory_still_draws_box(self):
        vis = Visualizer()
        track = create_mock_track("person")
        track["trajectory"] = []
        result = vis.draw_tracks(create_test_image(), [track])
        assert tuple(int(c) for c in result[100, 100]) == vis.colors["person"]

    def test_draw_stats_renders_text_overlay(self):
        vis = Visualizer()
        frame = create_test_image()
        result = vis.draw_stats(frame, {"car": 3, "person": 1})
        # White text pixels must be drawn in the top-left overlay area
        assert np.any(result[:120, :200] == 255)

    def test_format_track_label_includes_class_id_and_confidence(self):
        vis = Visualizer()
        track = {
            "id": 3,
            "bbox": (50, 50, 150, 150),
            "class_name": "ifv",
            "confidence": 0.85,
            "trajectory": [],
        }
        assert vis.format_track_label(track) == "ifv #3 0.85"

        vis.show_confidence = False
        assert vis.format_track_label(track) == "ifv #3"

        vis.show_confidence = True
        track_no_conf = {**track, "confidence": None}
        assert vis.format_track_label(track_no_conf) == "ifv #3"

    def test_draw_tracks_renders_class_and_confidence_in_label(self):
        vis = Visualizer()
        track_ifv = {
            "id": 3,
            "bbox": (100, 100, 200, 200),
            "class_name": "ifv",
            "confidence": 0.85,
            "trajectory": [],
        }
        track_tank = {**track_ifv, "class_name": "tank"}

        vis.show_confidence = True
        with_conf = vis.draw_tracks(create_test_image(), [track_ifv])
        vis.show_confidence = False
        without_conf = vis.draw_tracks(create_test_image(), [track_ifv])

        # Label area above the box (y in 70..100) must be wider when confidence is included
        assert np.count_nonzero(with_conf[70:100, 100:]) > np.count_nonzero(
            without_conf[70:100, 100:]
        )

        # Changing class name changes the rendered label pixels (even with same color)
        vis.set_class_colors({"tank": vis.colors["ifv"]})
        drawn_ifv = vis.draw_tracks(create_test_image(), [track_ifv])
        drawn_tank = vis.draw_tracks(create_test_image(), [track_tank])
        assert not np.array_equal(drawn_ifv[70:100, 100:], drawn_tank[70:100, 100:])
