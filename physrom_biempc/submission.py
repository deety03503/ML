"""Kaggle Smart Buildings submission entry point using PhysROM-BiEMPC."""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_KAGGLE_DIR = os.path.join(_ROOT_DIR, "kaggle_evaluation")
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer
except ImportError:
    if os.path.isdir(_KAGGLE_DIR) and _KAGGLE_DIR not in sys.path:
        sys.path.insert(0, _KAGGLE_DIR)
    from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer

from smart_buildings.baselines.physrom_biempc import PhysROMBiEMPCPolicy


class SubmissionPolicy(Policy):
    """Competition Policy wrapper delegating to PhysROM-BiEMPC."""

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        self._controller = PhysROMBiEMPCPolicy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self._controller.get_action(obs)


if __name__ == "__main__":
    SmartBuildingsInferenceServer(SubmissionPolicy).run()
