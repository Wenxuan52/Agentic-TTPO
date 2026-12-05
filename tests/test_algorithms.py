import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal, kl_divergence

from agentic_ttpo.algorithms import flow_grpo, sft
from agentic_ttpo.config import load
from agentic_ttpo.data import Condition, Episode
from agentic_ttpo.distributed import Ranks, global_batches


def test_joint_density_and_velocity_kl_match_gaussians():
    torch.manual_seed(10)
    before, after, old, current = torch.randn(4, 3, 2, 5)
    time = torch.tensor([1.0, 0.8, 0.25])
    step = torch.tensor([0.08, 0.24, 0.25])
    diffusion = torch.tensor([0.17, 0.15, 0.11])
    mean, std = flow_grpo.reverse_sde(before, current, time, step, diffusion)
    old_mean, old_std = flow_grpo.reverse_sde(before, old, time, step, diffusion)
    actual = Independent(Normal(mean, std), 2)
    baseline = Independent(Normal(old_mean, old_std), 2)
    torch.testing.assert_close(flow_grpo.gaussian_log_probability(after, mean, std), actual.log_prob(after))
    torch.testing.assert_close(flow_grpo.velocity_kl(current, old, time, step, diffusion),
                               kl_divergence(actual, baseline), rtol=1e-5, atol=1e-5)


def test_signed_ratio_clipping():
    state = torch.zeros(4, 1, 1)
    scalar = torch.full((4,), 0.5)
    diff = torch.full((4,), 0.2)
    mean, std = flow_grpo.reverse_sde(state, state, scalar, scalar, diff)
    density = flow_grpo.gaussian_log_probability(state, mean, std)
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5])
    advantage = torch.tensor([1.0, 1.0, -1.0, -1.0])
    total, _, _ = flow_grpo.loss(
        state, state, state, state, density - ratio.log(), advantage,
        scalar, scalar, diff, clip=0.2, kl_weight=0.1,
    )
    torch.testing.assert_close(total, -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage))


def test_group_indices_exclude_off_policy_actions():
    case = Condition("c", "task", "move", 10, {})
    episode = Episode("one", case, "move", "original", Path("path.h5"), 10, 1, query_steps=(0, 5))
    config = {"flow_grpo": {"group_size": 2, "advantage_epsilon": 1e-6}, "policy": {"denoise_steps": 3}}
    items, weights = flow_grpo.training_items([episode, replace(episode, id="two", reward=0)], config)
    assert len(items) == len(weights) == 12
    assert items[0][-1] > 0 and items[-1][-1] < 0
    _, weights = flow_grpo.training_items([episode, replace(episode, id="two", query_steps=(0,))], config)
    assert math.isclose(sum(weights[:6]), sum(weights[6:]))
    with pytest.raises(ValueError, match="behavior policy"):
        flow_grpo.training_items([replace(episode, source="refined")], config)


def test_overlapping_sft_windows_keep_edit_and_trajectory_mass():
    horizon, size, interval = 6, 11, (3, 8)
    weights = np.zeros(size)
    for window in sft.windows(size, horizon, 3, interval, 5.0):
        assert not window.action_weights[window.count:].any()
        weights[window.start : window.start + window.count] += (
            window.action_weights[:window.count] * window.mass / window.count
        )
    expected = np.ones(size)
    expected[slice(*interval)] = 5
    np.testing.assert_allclose(weights, expected / size, atol=1e-7)


def test_global_batch_ownership_and_zero_weight_padding():
    items = list(range(11))
    per_rank = [
        list(global_batches(items, [1.0] * len(items), 8, 2026, Ranks(rank, 4, torch.device("cpu"))))
        for rank in range(4)
    ]
    assert all(len(block) == 2 for rank_batches in per_rank for block in rank_batches)
    flat = [pair for rank_batches in per_rank for batch in rank_batches for pair in batch]
    assert sorted(index for index, mass in flat if mass) == items
    assert math.isclose(sum(mass for _, mass in flat), 16)


def test_recipe_uses_paper_counts_and_model_aliases():
    config = load("configs", "libero-plus", "fastwam", overrides=("agent.model=GPT-6.1 Sol",))
    assert list(config["benchmark"]["suite_sizes"].values()) == [2402, 2518, 2591, 2519]
    assert config["rollout"]["execute_steps"] == 10
    assert config["agent"]["model"] == "gpt-6.1-sol"
    assert config["agent"]["command"] == ["codex"]

    scaling = load("configs", "libero-plus", "fastwam", ("configs/experiments/search-scaling.yaml",),
                   ("agent.model=Claude Fable 5.2",))
    assert scaling["agent"]["model"] == "claude-fable-5-2"
    assert scaling["agent"]["command"][0] == "claude"
    assert scaling["agent"]["reasoning_effort"] == "medium"
