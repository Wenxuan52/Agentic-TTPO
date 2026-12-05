"""Episode files and window reads shared by all benchmarks and policies."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from agentic_ttpo.config import require_path


def json_write(path, value):
    """Write JSON atomically to the destination path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def json_rows(path):
    """Read episode rows from a JSON or JSON Lines manifest."""
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("episodes", data.get("conditions", data))
    if isinstance(data, dict):
        data = [case for cases in data.values() for case in cases]
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"Expected episode records in {path}")
    return data


def seed_for(*keys):
    """Derive a stable numeric seed from identifying values."""
    return int.from_bytes(hashlib.sha256(str(keys).encode()).digest()[:7], "big")


@dataclass(frozen=True)
class Condition:
    id: str
    task: str
    language: str
    limit: int
    metadata: dict


def conditions(config, limit=None):
    """Load the selected benchmark conditions and rollout budgets."""
    benchmark = config["benchmark"]
    rows = json_rows(require_path(benchmark["manifest"], "benchmark.manifest"))
    suite = benchmark.get("suite", "all")
    if suite != "all":
        rows = [row for row in rows if row.get("suite", suite).removeprefix("libero_") == suite]
    sizes = benchmark.get("suite_sizes", {})
    suite_count = sum(sizes.values()) if sizes and suite == "all" else sizes.get(suite)
    expected = benchmark.get("conditions_per_round", suite_count)
    if limit is None and expected is not None and len(rows) != expected:
        raise ValueError(f"Recipe requires {expected} conditions; manifest has {len(rows)}")
    if limit is not None:
        rows = rows[:limit]
    cases = []
    for row in rows:
        task = row.get("task", row.get("semantic_task", row.get("task_name")))
        language = row.get("language", row.get("instruction", ""))
        tag = row.get("condition_id", row.get("variant_id", row.get("episode_id")))
        if tag is None and task and "seed" in row:
            tag = f"{task}-{row['seed']}"
        fewer_steps = benchmark.get("max_steps")
        budget = next((row[k] for k in ("max_policy_steps", "step_limit", "max_steps", "horizon")
                       if k in row), benchmark.get("default_max_steps"))
        if tag is None or task is None or not isinstance(budget, int) or budget < 1:
            raise ValueError(f"Missing condition identity, task or step budget for {task}/{tag}")
        if fewer_steps is not None:
            budget = min(fewer_steps, budget)
        cases.append(Condition(str(tag), str(task), language, budget, row))
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("The selected panel needs distinct nonempty condition IDs")
    num_tasks = benchmark.get("num_tasks")
    if limit is None and num_tasks is not None and len({case.task for case in cases}) != num_tasks:
        raise ValueError(f"Recipe requires {num_tasks} distinct tasks in the manifest")
    return cases


@dataclass(frozen=True)
class Episode:
    id: str
    condition: Condition
    language: str
    source: str
    path: Path
    length: int
    reward: int
    edit: tuple[int, int] | None = None
    query_steps: tuple[int, ...] = ()
    rubric: dict | None = None


class EpisodeFile:
    """An observation at index t precedes action t, with one terminal observation."""

    def __init__(self, file, prototype):
        """Start an episode file with its initial observation."""
        self.file = file
        self.file.create_group("observations")
        self.append_observation(prototype)

    def _append(self, name, value):
        """Append one array to an expandable dataset."""
        value = np.asarray(value)
        if name not in self.file:
            self.file.create_dataset(
                name, shape=(0, *value.shape), maxshape=(None, *value.shape),
                chunks=(1, *value.shape), dtype=value.dtype,
                compression="lzf" if value.nbytes > 4096 else None,
            )
        values = self.file[name]
        values.resize(len(values) + 1, axis=0)
        values[-1] = value

    def append_observation(self, obs):
        """Append every field of a simulator observation."""
        for key, value in obs.items():
            self._append(f"observations/{key}", value)

    def append(self, action, following):
        """Append an action and its following observation."""
        self._append("actions", np.asarray(action, dtype=np.float32))
        self.append_observation(following)


@contextmanager
def episode_file(path, observation, *, retain=True):
    """Record an episode in a temporary file and publish it on completion."""
    if not retain:
        yield None
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    try:
        with h5py.File(temporary, "w") as handle:
            yield EpisodeFile(handle, observation)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def observation_at(handle, step):
    """Read all observation fields at a rollout step."""
    return {key: value[step] for key, value in handle["observations"].items()}


def read_window(item, policy, *, video=True):
    """Read the observations and actions for one training window."""
    episode, window = item
    with h5py.File(episode.path, "r") as handle:
        obs = observation_at(handle, window.start)
        action = handle["actions"][window.start : window.start + window.count]
        frames = None
        if video and policy.video_frames:
            offsets = np.minimum(
                episode.length, window.start + np.arange(policy.video_frames) * policy.video_stride
            )
            frames = [obs] + [observation_at(handle, int(index)) for index in offsets[1:]]
    return episode, window, obs, action, frames


def load_transition(item):
    """Read one denoising transition and its group advantage."""
    episode, position, denoise, advantage = item
    with h5py.File(episode.path, "r") as handle:
        obs = observation_at(handle, episode.query_steps[position])
        trace = handle["denoising"]
        states = trace["states"][position, denoise : denoise + 2]
        values = {field: trace[field][position, denoise] for field in (
            "reference_velocity", "old_log_probability", "time", "step", "diffusion",
        )}
    return {
        "obs": obs,
        "language": episode.language,
        "state": states[0],
        "following": states[1],
        **values,
        "advantage": advantage,
    }


def save_paths(path, paths):
    """Store the behavior policy's denoising paths in an episode file."""
    with h5py.File(path, "a") as handle:
        group = handle.create_group("denoising")
        for name in paths[0]:
            values = torch.stack([item[name] for item in paths]).numpy()
            group.create_dataset(name, data=values, chunks=(1, *values.shape[1:]))


def expert_episodes(config, output, ranks):
    """Admit declared expert data through the same episode format as rollouts."""
    episodes = []
    for index, source in enumerate(config["data"]["expert"]):
        if source["format"] == "libero-lerobot":
            episodes.extend(_libero_expert(source, config["benchmark"]["suite"], output / str(index), ranks))
        elif source["format"] == "episode-h5":
            manifest = require_path(source["manifest"], "expert manifest")
            for row in json_rows(manifest)[ranks.rank :: ranks.size]:
                path = require_path(str(manifest.parent / row["path"]), "expert episode")
                with h5py.File(path, "r") as handle:
                    length = len(handle["actions"])
                    if not length or any(len(column) != length + 1 for column in handle["observations"].values()):
                        raise ValueError(f"Misaligned expert observations and actions in {path}")
                case = Condition(str(row["id"]), row["task"], row["language"], length, row)
                episodes.append(Episode(case.id, case, case.language, "expert", path, length, 1))
        else:
            raise ValueError(f"Unknown expert format {source['format']}")
    return episodes


def _libero_expert(source, suite, output, ranks):
    """Convert the selected LIBERO-Plus demonstrations to episode files."""
    import av
    import pyarrow.parquet
    from scipy.spatial.transform import Rotation

    def frames(path):
        """Decode the first video stream into RGB frames."""
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                yield frame.to_ndarray(format="rgb24")

    root = require_path(source["root"], "LIBERO-Plus expert dataset root")
    suites = source["episodes_by_suite"] if suite == "all" else {suite: source["episodes_by_suite"][suite]}
    episodes = []
    for name, expected in suites.items():
        data = next((candidate for candidate in (root / name, root / f"libero_{name}", root)
                     if (candidate / "meta/info.json").is_file()), root / name)
        info = json.loads((data / "meta/info.json").read_text())
        rows = json_rows(data / "meta/episodes.jsonl")
        if expected != len(rows) or info["fps"] != 20:
            raise ValueError(f"LIBERO-Plus {name} metadata differs from the pinned release")
        keys = [key for key, spec in info["features"].items() if spec["dtype"] == "video"]
        front, = [key for key in keys if key.rsplit(".", 1)[-1] in ("front", "image", "agentview")]
        wrist, = [key for key in keys if key.rsplit(".", 1)[-1] in ("wrist", "wrist_image", "eye_in_hand")]
        for row in rows[ranks.rank :: ranks.size]:
            i, length = row["episode_index"], row["length"]
            label, = row["tasks"]
            target = output / name / f"{i:07d}.h5"
            if not target.is_file():
                fmt = {"episode_index": i, "episode_chunk": i // info["chunks_size"]}
                table = pyarrow.parquet.read_table(data / info["data_path"].format(**fmt),
                                                  columns=["action", "observation.state"]).to_pydict()
                action = np.asarray(table["action"], dtype=np.float32)
                state = np.asarray(table["observation.state"], dtype=np.float32)
                if action.shape != (length, 7) or state.shape != (length, 8):
                    raise ValueError(f"Unexpected action and state shapes in expert episode {name}/{i}")
                cameras = [frames(data / info["video_path"].format(video_key=key, **fmt)) for key in (front, wrist)]
                rotations = Rotation.from_rotvec(state[:, 3:6]).as_quat().astype(np.float32)

                def observation(t, left, right):
                    """Combine camera frames and proprioception at an expert step."""
                    return {
                        "agentview_image": left[::-1, ::-1].copy(),
                        "robot0_eye_in_hand_image": right[::-1, ::-1].copy(),
                        "robot0_eef_pos": state[t, :3],
                        "robot0_eef_quat": rotations[t],
                        "robot0_gripper_qpos": state[t, 6:],
                    }

                aligned = zip(*cameras, strict=True)
                first = observation(0, *next(aligned))
                with episode_file(target, first) as record:
                    previous = first
                    for t, pair in enumerate(aligned, start=1):
                        previous = observation(t, *pair)
                        record.append(action[t - 1], previous)
                    if len(record.file["observations/robot0_eef_pos"]) != length:
                        raise ValueError(f"Expert frames do not align with actions in {name}/{i}")
                    record.append(action[-1], previous)
            if length < 1:
                raise ValueError(f"Empty expert episode {name}/{i}")
            case = Condition(f"{name}-{i}", label, label, length, row)
            episodes.append(Episode(case.id, case, label, "expert", target, length, 1))
    return episodes
