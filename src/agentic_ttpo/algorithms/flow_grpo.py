"""Action-chunk Flow-GRPO from Eqs. (5)–(9) and Appendix B."""

from dataclasses import dataclass
from math import log, pi
from typing import Callable

import torch
from torch import Tensor


def group_advantages(rewards: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Normalize rewards within groups that share a task and initial state."""
    if rewards.ndim < 1 or rewards.shape[-1] < 2 or epsilon <= 0:
        raise ValueError("Flow-GRPO needs at least two rollouts per group and positive epsilon")
    values = rewards.float()
    return (values - values.mean(-1, keepdim=True)) / (
        values.std(-1, correction=0, keepdim=True) + epsilon
    )


def time_grid(steps: int, shift: float, *, device: torch.device | str) -> Tensor:
    if steps < 2 or shift <= 0:
        raise ValueError("SDE sampling needs at least two steps and positive time shift")
    t = torch.linspace(1, 0, steps + 1, device=device)
    return shift * t / (1 + (shift - 1) * t)


def diffusion_profile(times: Tensor, scale: float) -> Tensor:
    if scale <= 0:
        raise ValueError("A deterministic action sampler does not have a Gaussian density")
    # Use the first interior time in the singular denominator at t=1.
    starts = times[:-1]
    denominator = 1 - torch.where(starts == 1, times[1], starts)
    return scale * (starts / denominator).sqrt()


def _broadcast(values: Tensor, target: Tensor) -> Tensor:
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
        return self.states[:, -1]


@torch.no_grad()
def sample_path(
    velocity: Callable[[Tensor, Tensor], Tensor],
    noise: Tensor,
    times: Tensor,
    diffusion: Tensor,
    draw_noise: Callable[[Tensor], Tensor],
) -> FlowPath:
    """Record the behavior density and velocity from the very same model call."""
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
    """Return the per-transition total, policy, and KL losses for shared reduction."""
    mean, std = reverse_sde(before, velocity, time, step, diffusion)
    log_ratio = gaussian_log_probability(following, mean, std) - old_log_probability.float()
    advantage = advantage.float()
    # Sign-aware clipping gives exactly min(r*A, clip(r)*A) without exponentiating
    # ratios that the clipped objective would discard. Zero advantages need no ratio.
    log_ratio = torch.where(advantage > 0, log_ratio.clamp(max=log(1 + clip)), log_ratio)
    log_ratio = torch.where(advantage < 0, log_ratio.clamp(min=log(1 - clip)), log_ratio)
    log_ratio = torch.where(advantage == 0, 0, log_ratio)
    policy = -(advantage * log_ratio.exp())
    kl = velocity_kl(velocity, reference_velocity, time, step, diffusion)
    return policy + kl_weight * kl, policy, kl


def training_items(episodes, config):
    """Keep groups intact and include every executed policy query and denoising step."""
    groups = {}
    for episode in episodes:
        if episode.source != "original" or not episode.query_steps:
            raise ValueError("Flow-GRPO requires traces sampled by the round's behavior policy")
        groups.setdefault(episode.condition.id, []).append(episode)
    options = config["flow_grpo"]
    items, masses = [], []
    for group in groups.values():
        if len(group) != options["group_size"]:
            raise ValueError("A Flow-GRPO group is missing one or more sampled rollouts")
        rewards = torch.tensor([episode.reward for episode in group])
        advantages = group_advantages(rewards, epsilon=options["advantage_epsilon"]).tolist()
        for episode, advantage in zip(group, advantages, strict=True):
            denoise_steps = config["policy"]["denoise_steps"]
            mass = 1 / (len(group) * len(episode.query_steps) * denoise_steps)
            for query in range(len(episode.query_steps)):
                for denoise in range(denoise_steps):
                    items.append((episode, query, denoise, advantage))
                    masses.append(mass)
    return items, masses


def objective(policy, items, config):
    from torch.utils.data import default_collate

    condition = policy.prepare([item["obs"] for item in items], [item["language"] for item in items])
    columns = {
        key: default_collate([item[key] for item in items]).to(policy.device)
        for key in ("state", "following", "reference_velocity", "old_log_probability",
                    "advantage", "time", "step", "diffusion")
    }
    before = columns.pop("state")
    velocity = policy.velocity(policy.prepare_flow(condition), before, columns["time"])
    objective_loss, _, _ = loss(
        velocity, before=before, **columns,
        clip=config["flow_grpo"]["clip"], kl_weight=config["train"]["reference_weight"],
    )
    return objective_loss
