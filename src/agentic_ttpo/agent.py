"""One bounded local-edit search. Proposals are data consumed by the rollout pool."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from agentic_ttpo.data import Episode, json_write, observation_at
from agentic_ttpo.rollout import Edit, Rollout


@dataclass
class Failure:
    parent: Episode
    actions: np.ndarray
    anchors: list[int]
    images: list[Path]
    evidence: list[dict]
    feedback: list[dict] = field(default_factory=list)


def prepare_failure(episode, directory, rollout):
    """Build the evidence and legal edit anchors for a failed rollout."""
    maximum = min(episode.length - 1, episode.condition.limit - rollout["edit_horizon"])
    anchors = list(range(0, maximum + 1, rollout["anchor_stride"]))
    if not anchors:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    images, evidence = [], []
    with h5py.File(episode.path, "r") as handle:
        actions = handle["actions"][:]
        times = np.unique(np.linspace(0, episode.length, min(9, episode.length + 1), dtype=int))
        for time in times:
            observation = observation_at(handle, int(time))
            evidence.append({"step": int(time), "state": {
                key: np.asarray(value).round(5).tolist() for key, value in observation.items()
                if value.ndim <= 1 and value.size < 128
            }})
            for key, value in observation.items():
                if value.ndim == 3 and value.shape[-1] == 3 and value.dtype == np.uint8:
                    path = directory / f"{time:04d}-{key}.jpg"
                    if key in {"agentview_image", "robot0_eye_in_hand_image"}:
                        value = value[::-1, ::-1]
                    Image.fromarray(value).save(path, quality=86)
                    images.append(path)
    return Failure(episode, actions, anchors, images, evidence)


def parse_edit(value, failure, horizon, model_output, libero):
    """Validate a proposed chunk edit and convert it to a rollout command."""
    start = value.get("start_step")
    if type(start) is not int or start not in failure.anchors:
        raise ValueError("Choose one of the provided anchor steps")
    if libero:
        program = value["program"]
        operations = {
            "move": {"op", "position", "steps"},
            "grip": {"op", "closed", "steps"},
            "wait": {"op", "steps"},
            "replay": {"op", "start", "end"},
        }
        if not isinstance(program, list) or not 1 <= len(program) <= horizon:
            raise ValueError("Expected a short list of local operations")
        for operation in program:
            if not isinstance(operation, dict) or set(operation) != operations.get(operation.get("op")):
                raise ValueError("Unexpected local operation or arguments")
            if operation["op"] == "replay":
                lower, upper = operation["start"], operation["end"]
                if type(lower) is not int or type(upper) is not int or not 0 <= lower < upper <= len(failure.actions):
                    raise ValueError("Replay indices must select recorded parent actions")
                continue
            if type(operation["steps"]) is not int or not 1 <= operation["steps"] <= horizon:
                raise ValueError("Invalid operation length")
            if operation["op"] == "move":
                target = np.asarray(operation["position"], dtype=float)
                if target.shape != (3,) or not np.isfinite(target).all():
                    raise ValueError("Move needs a finite XYZ target")
            if operation["op"] == "grip" and type(operation["closed"]) is not bool:
                raise ValueError("Grip needs a boolean closed value")
        return Edit(start, program=program)
    actions = np.asarray(value["actions"], dtype=np.float32)
    if actions.shape != (horizon, model_output) or not np.isfinite(actions).all():
        raise ValueError(f"Expected exactly {horizon} finite {model_output}-D commands")
    return Edit(start, actions=actions)


def propose(failure, attempt, root, config):
    """Ask the configured agent for one local edit and record the result."""
    settings, rollout = config["agent"], config["rollout"]
    parent = failure.parent
    directory = (root / parent.id / f"attempt-{attempt:02d}").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "response.json"
    libero = config["benchmark"]["name"] == "libero-plus"
    horizon = rollout["edit_horizon"]
    dimension = config["policy"].get("native_action_dim", 7)
    if libero:
        interface = (
            'Return a JSON object with integer "start_step", string "diagnosis", and "program". '
            'The program is a list of objects in one of these forms: '
            '{"op":"move","position":[x,y,z],"steps":N}, {"op":"grip","closed":true,"steps":N}, '
            '{"op":"wait","steps":N}, {"op":"replay","start":i,"end":j}. '
            'Move targets are in world meters and replay indices refer to the original actions. '
            'Include enough wait or replay actions to fill the local edit budget.'
        )
    else:
        interface = (
            f'Return a JSON object with integer "start_step", string "diagnosis", and "actions" '
            f'containing exactly {horizon} native actions of dimension {dimension}. '
            'Follow the observed command conventions and units.'
        )
    prompt = (
        f"Task: {parent.language}\n"
        f"This rollout failed after {parent.length} steps. Select one legal anchor, "
        f"replace at most one {horizon}-step interval, and let the same policy finish. "
        "Keep the original prefix. Use the simulator evidence and earlier candidate results. "
        "Return only JSON.\n"
        f"{interface}\n"
        f"Legal anchors: {failure.anchors}\n"
        f"Measured state samples: {json.dumps(failure.evidence)}\n"
        f"Previous attempts: {json.dumps(failure.feedback)}\n"
        f"Images in order: {', '.join(path.name for path in failure.images)}\n"
        f"Original actions: {json.dumps(failure.actions.astype(float).round(5).tolist(), separators=(',', ':'))}"
    )
    command = settings["command"]
    if len(command) == 1 and Path(command[0]).name == "codex":
        command = [
            *command, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
            "--disable", "shell_tool", "--model", settings["model"],
            "-c", f'model_reasoning_effort="{settings["reasoning_effort"]}"',
            "--output-last-message", str(output),
        ]
        if failure.images:
            command += ["--image", ",".join(str(path) for path in failure.images)]
        command.append("-")
    else:
        image_paths = [str(path.resolve()) for path in failure.images]
        if image_paths:
            prompt += "\nEvidence images: " + "\n".join(image_paths)
        command = [part.format(model=settings["model"], reasoning_effort=settings["reasoning_effort"],
                               output=str(output), images=",".join(image_paths),
                               evidence_dir=str(directory.parent / "evidence")) for part in command]
    try:
        result = subprocess.run(
            command, input=prompt, cwd=directory, encoding="utf-8", capture_output=True,
            timeout=settings["timeout_seconds"], check=False,
            env={key: value for key, value in os.environ.items() if not key.startswith("AIHC_")},
        )
    except subprocess.TimeoutExpired:
        feedback = {"attempt": attempt, "error": "Agent request timed out"}
        json_write(directory / "result.json", feedback)
        return None, feedback
    raw = output.read_text() if output.exists() else result.stdout
    try:
        if result.returncode != 0:
            raise ValueError(f"Agent command returned exit status {result.returncode}")
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.partition("\n")[2][:-3].strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Agent response must be an object")
        json_write(directory / "proposal.json", value)
        edit = parse_edit(value, failure, horizon, dimension, libero)
    except (ValueError, KeyError, TypeError) as exc:
        feedback = {"attempt": attempt, "error": str(exc)}
        json_write(directory / "result.json", feedback)
        return None, feedback
    return Rollout(parent.condition, 0, directory / "trajectory.h5", parent, edit, "refined"), None


def refine(pool, originals, config, root):
    """Search failed episodes and collect the accepted edits."""
    settings = config["agent"]
    if not settings["enabled"]:
        return [], {}
    failures = {}
    for episode in originals:
        if not episode.reward:
            failure = prepare_failure(episode, root / episode.id / "evidence", config["rollout"])
            if failure is not None:
                failures[episode.id] = failure
    accepted, accepted_at = [], {}
    with ThreadPoolExecutor(max_workers=settings["concurrency"]) as executor:
        for attempt in range(1, settings["attempts"] + 1):
            if not failures:
                break
            outstanding = list(failures.values())
            futures = [executor.submit(propose, failure, attempt, root, config) for failure in outstanding]
            candidates, mapping = [], {}
            for failure, future in zip(outstanding, futures, strict=True):
                job, failure_result = future.result()
                if job is None:
                    failure.feedback.append(failure_result)
                else:
                    candidates.append(job)
                    mapping[job.path] = job
            results = pool.collect(candidates)
            paired = {}
            if settings.get("require_failed_control"):
                controls = []
                for candidate in results:
                    job = mapping[candidate.path]
                    if not candidate.reward:
                        continue
                    actions = failures[job.parent.id].actions
                    start, end = job.edit.start, job.edit.start + config["rollout"]["edit_horizon"]
                    if end <= len(actions):
                        controls.append(Rollout(job.condition, 0, job.path.with_name("control.h5"), job.parent,
                                                Edit(start, actions=actions[start:end]), "control"))
                paired = {result.path.parent: result.reward for result in pool.collect(controls)}
            for candidate in results:
                job = mapping[candidate.path]
                failure = failures[job.parent.id]
                admitted = bool(candidate.reward)
                record = {"attempt": attempt, "steps": candidate.length, "edit": candidate.edit,
                          "rubric": candidate.rubric, "reward": candidate.reward}
                if admitted and settings.get("require_failed_control"):
                    record["control_reward"] = paired.get(job.path.parent)
                    admitted = record["control_reward"] == 0
                record["admitted"] = admitted
                failure.feedback.append(record)
                json_write(job.path.with_name("result.json"), record)
                if admitted:
                    accepted.append(candidate)
                    accepted_at[job.parent.id] = attempt
                    del failures[job.parent.id]
    return accepted, accepted_at
