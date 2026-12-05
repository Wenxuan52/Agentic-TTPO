"""Flow-matching SFT on expert, original-success, or accepted-refinement windows."""

import random
from dataclasses import dataclass
from functools import partial
from typing import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import default_collate

from agentic_ttpo.data import read_window, seed_for


@dataclass(frozen=True)
class Window:
    start: int
    count: int
    action_weights: np.ndarray
    mass: float


def windows(
    length: int, horizon: int, stride: int, edit: tuple[int, int] | None, edit_weight: float
) -> Iterator[Window]:
    """Use the archived SFT overlap correction and keep padded steps at zero weight."""
    if min(length, horizon, stride) < 1 or stride > horizon or edit_weight < 0:
        raise ValueError("Invalid SFT window settings")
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
    """Weight a frame by the fraction of its preceding actions inside the edit."""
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
    """Reduce native model flow errors [B, H, D] to one loss per training item."""
    if token_losses.ndim != 3 or weights.shape != token_losses.shape[:2]:
        raise ValueError("SFT requires unreduced action errors and matching action weights")
    return (token_losses.float().mean(-1) * weights).sum(-1) / valid_actions.clamp_min(1)


def training_items(episodes, config, seed):
    """Choose successful episodes once, then expand them into training windows."""
    options = config["sft"]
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


def load_item(item, policy, options, *, video=True):
    episode, window, obs, actions, frames = read_window(item, policy, video=video)
    sample = {
        "obs": obs, "language": episode.language, "actions": policy.pad(actions),
        "count": window.count, "action_weights": window.action_weights,
    }
    if frames is not None:
        sample["frames"] = frames
        sample["frame_weights"] = video_frame_weights(
            window.start, episode.length, policy.video_frames, policy.video_stride,
            episode.edit, options["edit_weight"],
        )
    return sample


@torch.no_grad()
def anchor(policy, item, seed):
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
    items, masses = training_items(episodes, config, seed)
    loader = partial(load_item, policy=policy, options=config["sft"])
    if not config["train"]["reference_weight"]:
        return items, masses, loader

    anchors = {}
    for episode, window in items[ranks.rank :: ranks.size]:
        sample = loader((episode, window), video=False)
        key = (str(episode.path), window.start)
        anchors[key] = anchor(policy, sample, seed_for(seed, episode.condition.id, window.start))
    # Store round-frozen targets on the shared filesystem to avoid CPU tensor collectives.
    torch.save(anchors, directory / f"reference-{ranks.rank:03d}.pt")
    ranks.barrier()
    anchors = {
        key: value for rank in range(ranks.size)
        for key, value in torch.load(directory / f"reference-{rank:03d}.pt",
                                     map_location="cpu", weights_only=True).items()
    }

    def load(item):
        episode, window = item
        sample = loader(item)
        sample["anchor"] = anchors[str(episode.path), window.start]
        return sample

    return items, masses, load


def objective(policy, items, config):
    options = config["sft"]
    obs, language = [item["obs"] for item in items], [item["language"] for item in items]
    weights = default_collate([item["action_weights"] for item in items]).to(policy.device)
    count = torch.tensor([item["count"] for item in items], device=policy.device)
    context = policy.prepare(obs, language, [item["actions"] for item in items])
    if policy.video_frames:
        total = policy.supervised(context, items, options)
    else:
        total = options["action_weight"] * weighted_actions(policy.supervised_errors(context), weights, count)
    reference_weight = config["train"]["reference_weight"]
    if not reference_weight:
        return total
    states, times, frozen = [value.to(policy.device) for value in default_collate([item["anchor"] for item in items])]
    predicted = policy.rollout_velocity(context, states, times).float()
    mask = torch.arange(predicted.shape[1], device=count.device)[None] < count[:, None]
    error = (predicted[..., :policy.native_dim] - frozen[..., :policy.native_dim]).square().mean(-1)
    return total + reference_weight * (error * mask).sum(-1) / count.clamp_min(1)
