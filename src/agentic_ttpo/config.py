"""Read one experiment recipe with optional YAML layers and CLI overrides."""

import os
import re
import sys
from pathlib import Path

import yaml

RECIPES = {
    ("libero-plus", "fastwam"): "fastwam-libero-plus",
    ("libero-plus", "pi05"): "pi05-libero-plus",
    ("robocasa", "pi05"): "pi05-robocasa",
    ("robotwin-randomized", "pi05"): "pi05-robotwin-randomized",
}


def read(path):
    """Read a YAML mapping from a recipe file."""
    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def merge(base, override):
    """Apply an override mapping recursively to a base recipe."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def expand(value):
    """Expand environment variables in recipe values."""
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item) for item in value]
    return os.path.expandvars(value) if isinstance(value, str) else value


def require_path(value, label):
    """Resolve an existing file or directory from a recipe value."""
    if not value or re.search(r"\$\{[^}]+\}", os.fspath(value)):
        raise ValueError(f"Set {label} in the recipe or environment ({value})")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label}: {path}")
    return path


def add_source(value, label):
    """Add a source checkout and its source directory to the import path."""
    path = require_path(value, label)
    for directory in (path, path / "src"):
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return path


def load(root, benchmark, model, overlays=(), overrides=()):
    """Resolve the benchmark, policy, and overrides into one recipe."""
    root = Path(root)
    try:
        recipe = RECIPES[benchmark, model]
    except KeyError:
        raise ValueError(f"No recipe for {model} on {benchmark}") from None
    config = merge(read(root / "defaults.yaml"), read(root / f"{recipe}.yaml"))
    for path in overlays:
        merge(config, read(path))
    for setting in overrides:
        key, separator, value = setting.partition("=")
        if not separator or not all(key.split(".")):
            raise ValueError(f"Expected section.key=value, got {setting}")
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
    config = expand(config)
    registry = read(root / "agents.yaml")
    agent = config["agent"]
    agent["model"] = registry["models"].get(agent["model"], agent["model"])
    if agent["command"] is None:
        provider = "claude" if agent["model"].startswith("claude-") else "codex"
        agent["command"] = registry["commands"][provider]
    validate(config)
    return config


def validate(config):
    """Validate training, rollout, and agent settings for the resolved recipe."""
    rollout, policy, train = (config[name] for name in ("rollout", "policy", "train"))
    flow = config["flow_grpo"]
    if flow["failure_sample_weight"] not in ("zero", "negative"):
        raise ValueError("flow_grpo.failure_sample_weight must be zero or negative")
    if train["backend"] not in {"ddp", "deepspeed", "fsdp"}:
        raise ValueError("Choose ddp, deepspeed or fsdp")
    if train["precision"] not in {"fp32", "bf16"}:
        raise ValueError("Choose fp32 or bf16")
    for name, value in {
        "rounds": config["rounds"],
        "policy.horizon": policy["horizon"],
        "policy.denoise_steps": policy["denoise_steps"],
        "policy.action_dim": policy["action_dim"],
        "rollout.execute_steps": rollout["execute_steps"],
        "rollout.anchor_stride": rollout["anchor_stride"],
        "rollout.edit_horizon": rollout["edit_horizon"],
        "rollout.workers_per_rank": rollout["workers_per_rank"],
        "rollout.inference_batch_size": rollout["inference_batch_size"],
        "train.epochs": train["epochs"],
        "train.window_stride": train["window_stride"],
        "train.global_batch_size": train["global_batch_size"],
        "train.micro_batch_size": train["micro_batch_size"],
    }.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max(rollout["execute_steps"], train["window_stride"]) > policy["horizon"]:
        raise ValueError("Execution or training stride exceeds the action horizon")
    if policy["denoise_steps"] < 2 or policy["time_shift"] <= 0:
        raise ValueError("Set at least two denoising steps and a positive time shift")
    if rollout["inference_batch_size"] > rollout["workers_per_rank"]:
        raise ValueError("Inference batch exceeds the number of rollout workers")
    if train["reference_weight"] < 0 or not 0 < flow["clip"] < 1:
        raise ValueError("Invalid KL coefficient or clipping range")
    if flow["group_size"] < 2:
        raise ValueError("Flow-GRPO needs at least two samples per initial condition")
    for name in ("diffusion_scale", "advantage_epsilon"):
        if flow[name] <= 0:
            raise ValueError(f"flow_grpo.{name} must be positive")
    if not set(config["data"]["train_on"]) <= {"original", "refined", "expert"}:
        raise ValueError("Training sources are original, refined and expert")
    if config["agent"]["enabled"] and config["agent"]["attempts"] < 1:
        raise ValueError("Agent search needs at least one attempt")
    if config["rounds"] > 1 and not train["save_checkpoints"]:
        raise ValueError("Multi-round training needs the round checkpoint")
    for name, value in {
        "train.max_updates": train["max_updates"],
        "benchmark.max_steps": config["benchmark"].get("max_steps"),
    }.items():
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if set(config["data"].get("limits", {})) - {"original", "refined", "expert"}:
        raise ValueError("Data limits must refer to original, refined or expert sources")
    effort = config["agent"]["reasoning_effort"]
    if effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
        raise ValueError(f"Unknown reasoning effort {effort}")
