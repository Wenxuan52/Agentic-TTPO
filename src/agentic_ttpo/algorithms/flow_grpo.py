"""Action-chunk Flow-GRPO with zero or negative failure sample weights."""

import random
from dataclasses import dataclass
from functools import partial
from math import log, pi
from typing import Callable, Iterator

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import default_collate

from agentic_ttpo.data import load_transition, read_window, seed_for


def uses_grouped_rollouts(config):
    """Select stochastic rollout groups for signed advantages."""
    return config["flow_grpo"]["failure_sample_weight"] == "negative"


def group_advantages(rewards: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Normalize rewards within groups that share a task and initial state."""
    if rewards.ndim < 1 or rewards.shape[-1] < 2 or epsilon <= 0:
        raise ValueError("Flow-GRPO needs at least two rollouts per group and positive epsilon")
    values = rewards.float()
    return (values - values.mean(-1, keepdim=True)) / (
        values.std(-1, correction=0, keepdim=True) + epsilon
    )


def time_grid(steps: int, shift: float, *, device: torch.device | str) -> Tensor:
    """Build a shifted denoising schedule from one to zero."""
    if steps < 2 or shift <= 0:
        raise ValueError("SDE sampling needs at least two steps and positive time shift")
    t = torch.linspace(1, 0, steps + 1, device=device)
    return shift * t / (1 + (shift - 1) * t)


def diffusion_profile(times: Tensor, scale: float) -> Tensor:
    """Compute the diffusion scale at the start of each transition."""
    if scale <= 0:
        raise ValueError("Diffusion scale must be positive")
    # Use the first interior time in the singular denominator at t=1.
    starts = times[:-1]
    denominator = 1 - torch.where(starts == 1, times[1], starts)
    return scale * (starts / denominator).sqrt()


def _broadcast(values: Tensor, target: Tensor) -> Tensor:
    """Align transition scalars with an action tensor's dimensions."""
    return values.reshape(values.shape + (1,) * (target.ndim - values.ndim))


def reverse_sde(
    state: Tensor, velocity: Tensor, time: Tensor, step: Tensor, diffusion: Tensor
) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation of one Euler transition toward time zero."""
    x = state.float()
    u, h, sigma = [_broadcast(value.to(device=state.device, dtype=torch.float32), state)
                   for value in (time, step, diffusion)]
    drift = (1 + sigma.square() * (1 - u) / (2 * u)) * velocity.float()
    drift = drift + sigma.square() * state.float() / (2 * u)
    return x - h * drift, sigma * h.sqrt()


def gaussian_log_probability(following: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Sum the Gaussian log density across the action chunk."""
    component = -0.5 * ((following.float() - mean) / std).square() - std.log() - 0.5 * log(2 * pi)
    # Both action axes belong to one Gaussian draw. Keep each transition separate.
    return component.sum(dim=(-2, -1))


def velocity_kl(
    velocity: Tensor, reference: Tensor, time: Tensor, step: Tensor, diffusion: Tensor
) -> Tensor:
    """Closed-form KL of two equal-covariance Gaussian denoising transitions."""
    u, h, sigma = (value.to(device=velocity.device, dtype=torch.float32)
                   for value in (time, step, diffusion))
    coefficient = h / 2 * (1 / sigma + sigma * (1 - u) / (2 * u)).square()
    return coefficient * (velocity.float() - reference.float()).square().sum(dim=(-2, -1))


@dataclass(frozen=True)
class FlowPath:
    states: Tensor
    reference_velocity: Tensor
    old_log_probability: Tensor
    time: Tensor
    step: Tensor
    diffusion: Tensor

    @property
    def action(self) -> Tensor:
        """Return the final denoised action chunk."""
        return self.states[:, -1]


@torch.no_grad()
def sample_path(
    velocity: Callable[[Tensor, Tensor], Tensor],
    noise: Tensor,
    times: Tensor,
    diffusion: Tensor,
    draw_noise: Callable[[Tensor], Tensor],
) -> FlowPath:
    """Sample a denoising path and record its behavior densities and velocities."""
    states, velocities, log_probabilities = [noise.float()], [], []
    batch = noise.shape[0]
    steps = times[:-1] - times[1:]
    for time, step, sigma in zip(times[:-1], steps, diffusion, strict=True):
        x = states[-1]
        v = velocity(x, time.expand(batch)).float()
        mean, std = reverse_sde(x, v, time, step, sigma)
        following = mean + std * draw_noise(x)
        states.append(following)
        velocities.append(v)
        log_probabilities.append(gaussian_log_probability(following, mean, std))
    return FlowPath(
        torch.stack(states, dim=1), torch.stack(velocities, dim=1),
        torch.stack(log_probabilities, dim=1), times[:-1], steps, diffusion,
    )


def loss(
    velocity: Tensor,
    before: Tensor,
    following: Tensor,
    reference_velocity: Tensor,
    old_log_probability: Tensor,
    advantage: Tensor,
    time: Tensor,
    step: Tensor,
    diffusion: Tensor,
    *,
    clip: float,
    kl_weight: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the clipped policy loss and transition KL for each sample."""
    mean, std = reverse_sde(before, velocity, time, step, diffusion)
    log_ratio = gaussian_log_probability(following, mean, std) - old_log_probability.float()
    advantage = advantage.float()
    # Clip in log space according to the advantage sign.
    log_ratio = torch.where(advantage > 0, log_ratio.clamp(max=log(1 + clip)), log_ratio)
    log_ratio = torch.where(advantage < 0, log_ratio.clamp(min=log(1 - clip)), log_ratio)
    log_ratio = torch.where(advantage == 0, 0, log_ratio)
    policy = -(advantage * log_ratio.exp())
    kl = velocity_kl(velocity, reference_velocity, time, step, diffusion)
    return policy + kl_weight * kl, policy, kl


def grouped_items(episodes, config):
    """Build denoising samples weighted by group-relative rollout advantages."""
    groups = {}
    for episode in episodes:
        if episode.source != "original" or not episode.query_steps:
            raise ValueError("Flow-GRPO requires traces sampled by the round's behavior policy")
        groups.setdefault(episode.condition.id, []).append(episode)
    options = config["flow_grpo"]
    denoise_steps = config["policy"]["denoise_steps"]
    items, masses = [], []
    for group in groups.values():
        if len(group) != options["group_size"]:
            raise ValueError("A Flow-GRPO group is missing one or more sampled rollouts")
        rewards = torch.tensor([episode.reward for episode in group])
        advantages = group_advantages(rewards, epsilon=options["advantage_epsilon"]).tolist()
        for episode, advantage in zip(group, advantages, strict=True):
            mass = 1 / (len(group) * len(episode.query_steps) * denoise_steps)
            for query in range(len(episode.query_steps)):
                for denoise in range(denoise_steps):
                    items.append((episode, query, denoise, advantage))
                    masses.append(mass)
    return items, masses


def _transition_objective(policy, context, items, config):
    """Evaluate the likelihood ratio and analytic KL on stored transitions."""
    columns = {
        key: default_collate([item[key] for item in items]).to(policy.device)
        for key in ("state", "following", "reference_velocity", "old_log_probability",
                    "advantage", "time", "step", "diffusion")
    }
    before = columns.pop("state")
    velocity = policy.velocity(policy.prepare_flow(context), before, columns["time"])
    objective_loss, _, _ = loss(
        velocity, before=before, **columns,
        clip=config["flow_grpo"]["clip"], kl_weight=config["train"]["reference_weight"],
    )
    return objective_loss


@dataclass(frozen=True)
class Window:
    start: int
    count: int
    action_weights: np.ndarray
    mass: float


def windows(
    length: int, horizon: int, stride: int, edit: tuple[int, int] | None, edit_weight: float
) -> Iterator[Window]:
    """Weight overlapping action windows by valid actions and edit coverage."""
    if min(length, horizon, stride) < 1 or stride > horizon or edit_weight < 0:
        raise ValueError("Invalid action window settings")
    offsets = range(0, length, stride)
    coverage = np.zeros(length, dtype=np.int64)
    for start in offsets:
        coverage[start : start + horizon] += 1
    weights = np.ones(length, dtype=np.float32)
    if edit is not None:
        start, end = edit
        if not 0 <= start < end <= length:
            raise ValueError("The edit interval must lie inside the successful trajectory")
        weights[start:end] = edit_weight
    occurrences = coverage.sum().item()
    for start in offsets:
        count = min(horizon, length - start)
        padded = np.zeros(horizon, dtype=np.float32)
        active = slice(start, start + count)
        padded[:count] = occurrences / length / coverage[active] * weights[active]
        yield Window(start, count, padded, count / occurrences)


def video_frame_weights(
    start: int, length: int, frames: int, stride: int,
    edit: tuple[int, int] | None, edit_weight: float,
) -> np.ndarray:
    """Weight each frame by its preceding action interval's edit coverage."""
    weights = np.ones(frames, dtype=np.float32)
    if edit is not None:
        left, right = edit
        for frame in range(1, frames):
            end = start + frame * stride
            if end <= length:
                overlap = max(0, min(end, right) - max(end - stride, left))
                weights[frame] += (edit_weight - 1) * overlap / stride
    return weights


def weighted_actions(token_losses: Tensor, weights: Tensor, valid_actions: Tensor) -> Tensor:
    """Reduce per-action flow errors to one weighted loss per sample."""
    if token_losses.ndim != 3 or weights.shape != token_losses.shape[:2]:
        raise ValueError("Expected [B, H, D] action errors and [B, H] action weights")
    return (token_losses.float().mean(-1) * weights).sum(-1) / valid_actions.clamp_min(1)


def successful_items(episodes, config, seed):
    """Select successful examples and expand them into weighted action windows."""
    options = config["flow_grpo"]
    limits = config["data"].get("limits", {})
    selected = []
    for source in config["data"]["train_on"]:
        matching = sorted((ep for ep in episodes if ep.source == source and ep.reward),
                          key=lambda ep: str(ep.path))
        if source in limits:
            count = limits[source]
            if type(count) is not int or not 0 <= count <= len(matching):
                raise ValueError(f"Expected {count} successful {source} episodes, found {len(matching)}")
            matching = random.Random(seed_for(seed, source)).sample(matching, count)
        selected.extend(matching)

    items, masses = [], []
    for episode in selected:
        for window in windows(episode.length, config["policy"]["horizon"],
                              config["train"]["window_stride"], episode.edit, options["edit_weight"]):
            items.append((episode, window))
            masses.append(window.mass)
    return items, masses


def load_window(item, policy, edit_weight, *, video=True):
    """Read a flow-matching window with its action and optional video weights."""
    episode, window, obs, actions, frames = read_window(item, policy, video=video)
    sample = {
        "obs": obs, "language": episode.language, "actions": policy.pad(actions),
        "count": window.count, "action_weights": window.action_weights,
    }
    if frames is not None:
        sample["frames"] = frames
        sample["frame_weights"] = video_frame_weights(
            window.start, episode.length, policy.video_frames, policy.video_stride, episode.edit, edit_weight,
        )
    return sample


@torch.no_grad()
def reference_anchor(policy, item, seed):
    """Record the frozen policy's velocity at a sampled flow-matching state."""
    context = policy.prepare([item["obs"]], [item["language"]], [item["actions"]])
    actions = policy.encode_reference(context).float()
    rng = torch.Generator().manual_seed(seed)
    time = torch.rand(1, generator=rng).to(policy.device)
    noise = torch.randn(actions.shape, generator=rng).to(policy.device)
    state = (1 - time[:, None, None]) * actions + time[:, None, None] * noise
    with policy.autocast():
        prediction = policy.rollout_velocity(context, state, time)
    return state[0].cpu(), time[0].cpu(), prediction[0].cpu()


def prepare(policy, episodes, config, directory, ranks, seed):
    """Prepare training indices, sampling masses, and a loader for the selected weight."""
    if uses_grouped_rollouts(config):
        items, masses = grouped_items(episodes, config)
        return items, masses, load_transition

    items, masses = successful_items(episodes, config, seed)
    loader = partial(load_window, policy=policy, edit_weight=config["flow_grpo"]["edit_weight"])
    if not config["train"]["reference_weight"]:
        return items, masses, loader

    anchors = {}
    for episode, window in items[ranks.rank :: ranks.size]:
        sample = loader((episode, window), video=False)
        key = (str(episode.path), window.start)
        anchors[key] = reference_anchor(policy, sample, seed_for(seed, episode.condition.id, window.start))
    # Share frozen targets through the round directory.
    torch.save(anchors, directory / f"reference-{ranks.rank:03d}.pt")
    ranks.barrier()
    anchors = {
        key: value for rank in range(ranks.size)
        for key, value in torch.load(directory / f"reference-{rank:03d}.pt",
                                     map_location="cpu", weights_only=True).items()
    }

    def load(item):
        """Read a window and attach its frozen velocity target."""
        episode, window = item
        sample = loader(item)
        sample["anchor"] = anchors[str(episode.path), window.start]
        return sample

    return items, masses, load


def _window_objective(policy, context, items, config):
    """Compute the weighted flow-matching objective and reference penalty."""
    options = config["flow_grpo"]
    count = torch.tensor([item["count"] for item in items], device=policy.device)
    if policy.video_frames:
        total = policy.flow_matching(context, items, options)
    else:
        weights = default_collate([item["action_weights"] for item in items]).to(policy.device)
        total = options["action_weight"] * weighted_actions(policy.flow_matching_errors(context), weights, count)
    reference_weight = config["train"]["reference_weight"]
    if not reference_weight:
        return total
    states, times, frozen = [value.to(policy.device) for value in default_collate([item["anchor"] for item in items])]
    predicted = policy.rollout_velocity(context, states, times).float()
    mask = torch.arange(predicted.shape[1], device=count.device)[None] < count[:, None]
    error = (predicted[..., :policy.native_dim] - frozen[..., :policy.native_dim]).square().mean(-1)
    return total + reference_weight * (error * mask).sum(-1) / count.clamp_min(1)


def objective(policy, items, config):
    """Reduce the configured Flow-GRPO objective to one loss per sample."""
    grouped = uses_grouped_rollouts(config)
    actions = None if grouped else [item["actions"] for item in items]
    context = policy.prepare([item["obs"] for item in items], [item["language"] for item in items], actions)
    compute = _transition_objective if grouped else _window_objective
    return compute(policy, context, items, config)
