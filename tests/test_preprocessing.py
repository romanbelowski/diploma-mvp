"""Unit tests for the preprocessing module."""

import numpy as np
import pytest

from core.preprocessing import Preprocessor
from tests.test_utils import create_test_image


class TestPreprocessor:
    @pytest.mark.parametrize(
        "width,height,target,expected_scale",
        [
            (320, 240, (640, 640), 2.0),
            (1280, 720, (640, 640), 0.5),
            (800, 400, (640, 640), 0.8),
        ],
    )
    def test_preprocess_scales_and_pads_to_target(self, width, height, target, expected_scale):
        frame = np.full((height, width, 3), 200, dtype=np.uint8)
        preprocessor = Preprocessor(target)
        processed, scale = preprocessor.preprocess(frame)

        assert processed.shape == (target[1], target[0], 3)
        assert scale == pytest.approx(expected_scale, abs=1e-4)
        # Bottom padding band must stay zero for non-square landscape images
        scaled_h = int(height * expected_scale)
        if scaled_h < target[1]:
            assert np.all(processed[scaled_h:, :] == 0)
        assert np.any(processed[:scaled_h, :] == 200)

    def test_postprocess_scales_boxes_without_mutating_input(self):
        preprocessor = Preprocessor((640, 640))
        original = [{"bbox": [100, 100, 200, 200], "confidence": 0.9, "class": "tank"}]
        result = preprocessor.postprocess(original, scale=0.5, original_shape=(480, 640))

        assert result[0]["bbox"] == [200, 200, 400, 400]
        assert original[0]["bbox"] == [100, 100, 200, 200]

    def test_postprocess_clips_out_of_bounds_and_negative_coords(self):
        preprocessor = Preprocessor((640, 640))
        dets = [{"bbox": [-10, -20, 600, 700], "confidence": 0.9, "class": "car"}]
        result = preprocessor.postprocess(dets, scale=0.5, original_shape=(480, 640))

        x1, y1, x2, y2 = result[0]["bbox"]
        assert (x1, y1) == (0, 0)
        assert (x2, y2) == (640, 480)
