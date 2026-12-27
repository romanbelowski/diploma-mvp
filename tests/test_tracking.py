"""Behavioral multi-frame tests for the SORT-style Kalman tracker."""

import math

import numpy as np
import pytest

from core.tracking import Tracker


def _det(x1, y1, x2, y2, class_name="car", confidence=0.9):
    return {
        "bbox": (float(x1), float(y1), float(x2), float(y2)),
        "class_name": class_name,
        "confidence": confidence,
    }


class TestTrackerGeometry:
    def test_bbox_state_round_trip(self):
        tracker = Tracker()
        bbox = (40.0, 60.0, 140.0, 120.0)
        z = tracker._convert_bbox_to_z(bbox)
        state = np.vstack([z, np.zeros((3, 1))])
        restored = tracker._convert_x_to_bbox(state)
        assert restored == pytest.approx(bbox, abs=1e-4)

    def test_iou_identical_partial_and_disjoint(self):
        tracker = Tracker()
        box = (0.0, 0.0, 100.0, 100.0)
        assert tracker._iou(box, box) == pytest.approx(1.0)
        assert tracker._iou(box, (50.0, 0.0, 150.0, 100.0)) == pytest.approx(1.0 / 3.0)
        assert tracker._iou(box, (200.0, 200.0, 300.0, 300.0)) == 0.0
        assert tracker._iou((10.0, 10.0, 10.0, 10.0), box) == 0.0



    def test_iou_batch_matches_scalar_iou_and_handles_empty(self):
        tracker = Tracker()
        dets = np.array([[0, 0, 100, 100], [50, 0, 150, 100], [200, 200, 250, 250]], dtype=float)
        trks = np.array([[0, 0, 100, 100], [25, 0, 125, 100]], dtype=float)
        matrix = tracker._iou_batch(dets, trks)
        assert matrix.shape == (3, 2)
        for i, d in enumerate(dets):
            for j, t in enumerate(trks):
                assert matrix[i, j] == pytest.approx(tracker._iou(tuple(d), tuple(t)), abs=1e-6)
        assert tracker._iou_batch(np.empty((0, 4)), trks).shape == (0, 2)
        assert tracker._iou_batch(dets, np.empty((0, 4))).shape == (3, 0)


class TestTrackerMultiFrame:
    def test_id_persists_across_moving_frames_and_confirms_at_min_hits(self):
        tracker = Tracker(max_age=5, min_hits=3, iou_threshold=0.3)

        # Frame 1: newly created track has hits=0, not confirmed yet
        confirmed = tracker.update([_det(100, 100, 160, 140)])
        assert confirmed == []
        active = tracker.active_tracks()
        assert len(active) == 1
        first_id = active[0]["id"]

        # Frames 2 & 3: hits reach 1 then 2 (still < min_hits=3)
        assert tracker.update([_det(105, 102, 165, 142)]) == []
        assert tracker.update([_det(110, 104, 170, 144)]) == []

        # Frame 4: hits == 3 -> confirmed with the exact same ID and trajectory length 4
        confirmed = tracker.update([_det(115, 106, 175, 146)])
        assert len(confirmed) == 1
        assert confirmed[0]["id"] == first_id
        assert confirmed[0]["class_name"] == "car"
        assert len(confirmed[0]["trajectory"]) == 4

        # Continue moving for 6 more frames -> ID stays stable
        for step in range(5, 11):
            x = 100 + step * 5
            y = 100 + step * 2
            confirmed = tracker.update([_det(x, y, x + 60, y + 40)])
            assert len(confirmed) == 1
            assert confirmed[0]["id"] == first_id
            assert len(confirmed[0]["trajectory"]) == step

    def test_track_expires_after_max_age_without_detections(self):
        tracker = Tracker(max_age=3, min_hits=1, iou_threshold=0.3)
        tracker.update([_det(50, 50, 110, 90)])
        confirmed = tracker.update([_det(52, 50, 112, 90)])
        assert len(confirmed) == 1
        track_id = confirmed[0]["id"]

        # 2 missed frames: still alive (time_since_update 1, 2 < max_age=3)
        assert len(tracker.update([])) == 1
        assert tracker.active_tracks() == []
        assert len(tracker.update([])) == 1

        # 3rd missed frame: time_since_update == max_age -> pruned
        assert tracker.update([]) == []
        assert tracker.tracks == []

        # Reappearing detection gets a new ID
        tracker.update([_det(52, 50, 112, 90)])
        assert tracker.active_tracks()[0]["id"] != track_id

    def test_low_iou_detection_does_not_match_existing_track(self):
        tracker = Tracker(max_age=5, min_hits=1, iou_threshold=0.5)
        tracker.update([_det(0, 0, 50, 50, class_name="person")])
        # Slightly overlapping box with IoU < 0.5 must start a new track
        tracker.update([_det(35, 35, 85, 85, class_name="person")])
        ids = {t.id for t in tracker.tracks}
        assert len(ids) == 2

    def test_two_crossing_objects_keep_distinct_persistent_ids(self):
        tracker = Tracker(max_age=10, min_hits=2, iou_threshold=0.2)

        # Object A moves left->right at y=100; Object B moves top->bottom at x=200
        # They cross near (200, 100) around frame 5.
        trajectories = {
            "A": [(100 + i * 20, 100, 140 + i * 20, 140) for i in range(11)],
            "B": [(200, 0 + i * 20, 240, 40 + i * 20) for i in range(11)],
        }

        id_a = id_b = None
        for i in range(11):
            dets = [
                _det(*trajectories["A"][i], class_name="car"),
                _det(*trajectories["B"][i], class_name="tank"),
            ]
            tracker.update(dets)
            active = tracker.active_tracks()
            assert len(active) == 2
            by_cls = {t["class_name"]: t["id"] for t in active}
            if i == 0:
                id_a, id_b = by_cls["car"], by_cls["tank"]
                assert id_a != id_b
            else:
                assert by_cls["car"] == id_a
                assert by_cls["tank"] == id_b

    def test_reset_clears_tracks_and_restarts_ids(self):
        tracker = Tracker(max_age=5, min_hits=1)
        tracker.update([_det(10, 10, 60, 60)])
        tracker.update([_det(12, 10, 62, 60)])
        assert tracker.next_id == 1
        assert tracker.frame_count == 2

        tracker.reset()
        assert tracker.tracks == []
        assert tracker.frame_count == 0
        assert tracker.next_id == 0

        tracker.update([_det(10, 10, 60, 60)])
        assert tracker.active_tracks()[0]["id"] == 0

    def test_shrinking_box_prediction_stays_finite(self):
        """Regression test: shrinking tracks must not produce NaN bboxes when coasting."""
        tracker = Tracker(max_age=15, min_hits=1, iou_threshold=0.1)
        tracker.update([_det(100, 100, 300, 300)])
        tracker.update([_det(180, 180, 220, 220)])
        tracker.update([_det(190, 190, 210, 210)])
        # Coast without detections so negative scale velocity is applied repeatedly
        for _ in range(12):
            tracks = tracker.update([])
            assert all(float(t.kalman.x[2, 0]) > 0.0 for t in tracker.tracks)
            for t in tracks:
                assert all(math.isfinite(v) for v in t["bbox"])
