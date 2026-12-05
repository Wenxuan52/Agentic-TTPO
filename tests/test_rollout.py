import os

import h5py
import numpy as np
import pytest
import torch

from agentic_ttpo.data import Condition
from agentic_ttpo.rollout import Edit, Rollout, RolloutPool


class ShortEnvironment:
    def __init__(self, config, condition, scratch):
        """Start the fixture at position zero with the requested instruction."""
        self.x = 0.0
        self.language = condition.language

    def observe(self):
        """Return the fixture's current position."""
        return {"position": np.array([self.x], dtype=np.float32)}

    def step(self, action):
        """Advance the fixture and check its success threshold."""
        self.x += float(action[0])
        return self.observe(), self.x >= 4, False

    def close(self):
        """Complete the fixture episode."""
        pass

    def rubric(self, actions, success):
        """Report the fixture outcome and its visible device."""
        return {"x": self.x, "success": success, "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES")}


class NoMotionPolicy:
    @staticmethod
    def predict(batch, **kwargs):
        """Return the same short action chunk for each request."""
        return [(np.full((2, 1), 0.1, dtype=np.float32), None) for _ in batch]


@pytest.mark.parametrize("benchmark, parent_devices, worker_device", [
    ("fixture", None, None),
    ("robotwin-randomized", "3,7", "7"),
])
def test_same_prefix_then_single_edit(tmp_path, monkeypatch, benchmark, parent_devices, worker_device):
    """Check action-prefix replay and worker device ownership."""
    if parent_devices is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", parent_devices)
    policy = NoMotionPolicy()
    policy.device = torch.device("cpu" if worker_device is None else "cuda:1")
    config = {
        "benchmark": {"name": benchmark},
        "policy": {"name": "fixture"},
        "seed": 13,
        "rollout": {"workers_per_rank": 2, "inference_batch_size": 2, "execute_steps": 2},
    }
    first = Condition("first", "move", "move right", 8, {})
    second = Condition("second", "move", "move left", 6, {})
    with RolloutPool(config, policy, ShortEnvironment) as pool:
        parent, other = pool.collect([
            Rollout(first, 0, tmp_path / "original-first.h5"),
            Rollout(second, 0, tmp_path / "original-second.h5"),
        ])
        repaired, = pool.collect([Rollout(
            first, 0, tmp_path / "edited.h5", parent,
            Edit(2, actions=np.array([[1.0], [3.0]], dtype=np.float32)), "refined",
        )])
    assert (parent.reward, other.reward, repaired.reward) == (0, 0, 1)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == parent_devices
    assert all(episode.rubric["visible_device"] == worker_device for episode in (parent, other, repaired))
    assert repaired.edit == (2, 4)
    with h5py.File(parent.path) as original, h5py.File(repaired.path) as edited:
        np.testing.assert_array_equal(edited["actions"][:2], original["actions"][:2])
        assert len(edited["observations/position"]) == len(edited["actions"]) + 1
