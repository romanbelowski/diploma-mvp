"""Tests for the per-class metric extraction in scripts/evaluate.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate_script", SCRIPT)
assert spec is not None and spec.loader is not None
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

NAMES = {0: "car", 1: "ifv", 2: "person", 3: "tank"}


class FakeBox:
    """Stands in for ultralytics Metric: rows exist only for present classes."""

    def __init__(self, rows: dict[int, tuple[float, float, float, float]]) -> None:
        self.ap_class_index = list(rows)
        self._rows = list(rows.values())

    def class_result(self, i: int) -> tuple[float, float, float, float]:
        return self._rows[i]


def test_split_with_missing_classes_reports_only_present_classes():
    box = FakeBox({0: (0.8203, 0.7881, 0.8324, 0.5515), 2: (0.666, 0.4899, 0.5442, 0.2185)})
    result = evaluate.per_class_metrics(box, NAMES)
    assert list(result) == ["car", "person"]
    assert result["person"] == {
        "precision": 0.666,
        "recall": 0.4899,
        "mAP50": 0.5442,
        "mAP50_95": 0.2185,
    }


def test_split_with_all_classes_maps_rows_to_names():
    box = FakeBox({i: (0.1 * i, 0.2, 0.3, 0.4) for i in range(4)})
    result = evaluate.per_class_metrics(box, NAMES)
    assert list(result) == ["car", "ifv", "person", "tank"]
    assert result["tank"]["precision"] == 0.3
