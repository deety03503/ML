"""Tests for PhysROM calibration scenario selection."""

from __future__ import annotations

import tempfile
import unittest
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SCRIPT = ROOT / "scripts" / "calibrate_physrom.py"
SPEC = importlib.util.spec_from_file_location("calibrate_physrom", CALIBRATION_SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to load calibration script: {CALIBRATION_SCRIPT}")
CALIBRATION_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CALIBRATION_MODULE)
_holdout_scenarios = CALIBRATION_MODULE._holdout_scenarios
_build_lptf_tasks = CALIBRATION_MODULE._build_lptf_tasks
_save_checkpoint_atomic = CALIBRATION_MODULE._save_checkpoint_atomic
_load_checkpoint = CALIBRATION_MODULE._load_checkpoint


class HoldoutScenariosTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scenarios = [
            "building_train_1/fairbanks_1",
            "building_train_1/phoenix_5",
            "building_train_2/fairbanks_2",
        ]

    def test_no_filters_select_no_holdout_scenarios(self) -> None:
        self.assertEqual(_holdout_scenarios(self.scenarios, None, None), [])

    def test_building_filter_selects_matching_building(self) -> None:
        self.assertEqual(
            _holdout_scenarios(self.scenarios, "building_train_1", None),
            self.scenarios[:2],
        )

    def test_building_and_weather_filters_are_combined(self) -> None:
        self.assertEqual(
            _holdout_scenarios(self.scenarios, "building_train_1", "phoenix"),
            ["building_train_1/phoenix_5"],
        )

    def test_lptf_task_sorting_places_largest_building_first(self) -> None:
        pop = np.full((2, 8), 0.5, dtype=np.float64)
        scens = [
            "building_train_8/phoenix_1",
            "building_train_2/phoenix_6",
            "building_train_1/fairbanks_1",
        ]
        tasks = _build_lptf_tasks(pop, scens, 2)
        self.assertEqual(len(tasks), 6)
        # First two tasks must be building_train_2 (weight=85), last two building_train_8 (weight=30)
        self.assertTrue(all(t[2].startswith("building_train_2/") for t in tasks[:2]))
        self.assertTrue(all(t[2].startswith("building_train_8/") for t in tasks[-2:]))

    def test_atomic_checkpoint_roundtrip(self) -> None:
        rng = np.random.default_rng(20261206)
        _ = rng.standard_normal(4)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_file = Path(tmpdir) / "calibration_ckpt.json"
            payload = {
                "generation": 2,
                "mean": [0.5] * 8,
                "covariance": np.eye(8).tolist(),
                "sigma": 0.21,
                "best_u": [0.4] * 8,
                "best_score": 0.012345,
                "best_params": {"kappa_wx": 0.22},
                "rng_state": rng.bit_generator.state,
            }
            _save_checkpoint_atomic(ckpt_file, payload)
            loaded = _load_checkpoint(ckpt_file)
            self.assertEqual(loaded["generation"], 2)
            self.assertAlmostEqual(loaded["best_score"], 0.012345)
            self.assertFalse(ckpt_file.with_name("calibration_ckpt.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
