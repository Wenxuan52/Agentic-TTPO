"""Parallel simulator workers with one batched policy on each rank."""

import multiprocessing as mp
import os
import tempfile
import traceback
from dataclasses import dataclass, field, replace
from multiprocessing.connection import wait
from pathlib import Path

import h5py
import numpy as np

from agentic_ttpo.benchmarks import ENVIRONMENTS
from agentic_ttpo.data import Condition, Episode, episode_file, save_paths, seed_for


@dataclass(frozen=True)
class Edit:
    start: int
    actions: np.ndarray | None = None
    program: list | None = None


@dataclass(frozen=True)
class Rollout:
    condition: Condition
    index: int
    path: Path
    parent: Episode | None = None
    edit: Edit | None = None
    source: str = "original"


def _episode(connection, factory, config, scratch, job):
    """Run one simulator episode with an optional local edit."""
    env = factory(config["benchmark"], job.condition, scratch)
    if job.condition.language and env.language.strip().casefold() != job.condition.language.strip().casefold():
        env.close()
        raise ValueError(f"Instruction changed for {job.condition.id}")
    limit = job.condition.limit
    steps = []
    success = terminated = False
    interval = None
    try:
        obs = env.observe()
        with episode_file(job.path, obs, retain=job.source != "evaluation") as record:
            def append(action, following, reached):
                """Record an action and advance the stored observation and outcome."""
                nonlocal obs, success
                action = np.asarray(action, dtype=np.float32)
                steps.append(action)
                obs, success = following, reached
                if record is not None:
                    record.append(action, obs)

            def advance(actions):
                """Execute actions within the episode's remaining budget."""
                nonlocal terminated
                for action in actions:
                    if len(steps) == limit or success or terminated:
                        break
                    following, reached, terminated = env.step(action)
                    append(action, following, reached)

            if job.edit is not None:
                with h5py.File(job.parent.path, "r") as original:
                    old_actions = original["actions"][:]
                start = job.edit.start
                advance(old_actions[:start])
                if success or terminated or len(steps) != start:
                    raise ValueError("The original prefix did not replay to the requested anchor")
                if job.edit.program is not None:
                    try:
                        env.local_program(job.edit.program, old_actions, start, config["rollout"]["edit_horizon"],
                                          append, config["policy"]["name"])
                    except ValueError as exc:
                        return Episode(job.path.stem, job.condition, env.language, job.source, job.path,
                                       len(steps), 0, rubric={"valid": False, "error": str(exc)})
                else:
                    advance(job.edit.actions)
                interval = (start, len(steps))
                if interval[0] == interval[1]:
                    raise ValueError("The edit made no progress")
            while len(steps) < limit and not success and not terminated:
                connection.send(("query", (len(steps), obs, env.language)))
                actions = connection.recv()
                advance(actions)
                if len(actions) == 0:
                    raise ValueError("Policy returned no action")
    finally:
        env.close()
    rubric = env.rubric(steps, success)
    return Episode(
        job.path.stem, job.condition, env.language, job.source, job.path,
        len(steps), int(success), interval, rubric=rubric,
    )


def _worker(connection, factory, config, visible_device):
    """Serve rollout requests in a simulator worker process."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ASTRA_API_KEY",
                "AIHC_ACCESS_KEY_ID", "AIHC_SECRET_ACCESS_KEY"):
        os.environ.pop(key, None)
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    with tempfile.TemporaryDirectory(prefix="agentic-ttpo-sim-") as scratch:
        while True:
            request = connection.recv()
            if request is None:
                return
            try:
                output = _episode(connection, factory, config, Path(scratch), request)
                connection.send(("complete", output))
            except Exception:
                connection.send(("error", traceback.format_exc()))


@dataclass
class _Active:
    job: Rollout
    query_steps: list = field(default_factory=list)
    paths: list = field(default_factory=list)


class RolloutPool:
    def __init__(self, config, policy, factory=None):
        """Configure the simulator pool and the rank's inference policy."""
        self.config = config
        self.policy = policy
        self.factory = factory or ENVIRONMENTS[config["benchmark"]["name"]]
        self.workers = []

    def __enter__(self):
        """Start the simulator worker processes for this rank."""
        context = mp.get_context("spawn")
        visible_device = None
        if self.config["benchmark"]["name"] == "robotwin-randomized" and self.policy.device.type == "cuda":
            # The native CUDA planner uses device zero in each freshly spawned worker.
            index = self.policy.device.index or 0
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            visible_device = str(index) if visible is None else visible.split(",")[index].strip()
        try:
            for _ in range(self.config["rollout"]["workers_per_rank"]):
                parent, child = context.Pipe()
                worker = context.Process(
                    target=_worker, args=(child, self.factory, self.config, visible_device), daemon=True,
                )
                worker.start()
                child.close()
                self.workers.append((parent, worker))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        """Close worker connections and join the simulator processes."""
        for connection, worker in self.workers:
            try:
                connection.send(None)
            except (OSError, EOFError):
                pass
            connection.close()
        for _, worker in self.workers:
            worker.join(2)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
            if worker.is_alive():
                worker.kill()
                worker.join()
        self.workers.clear()

    def collect(self, jobs, *, stochastic=False):
        """Batch policy queries while simulator workers execute rollouts."""
        config = self.config["rollout"]
        jobs = iter(jobs)
        active, completed = {}, []

        def start(connection):
            """Send the next queued rollout to an available worker."""
            job = next(jobs, None)
            if job is not None:
                active[connection] = _Active(job)
                connection.send(job)

        for connection, _ in self.workers:
            start(connection)
        while active:
            ready = wait(active, timeout=config.get("worker_timeout_seconds", 900))
            if not ready:
                raise TimeoutError("No simulator worker reported an event")
            queries = []
            for connection in ready:
                state = active[connection]
                event, value = connection.recv()
                if event == "error":
                    raise RuntimeError(f"{state.job.condition.id} simulator worker failed\n{value}")
                if event == "query":
                    step, obs, language = value
                    seed = seed_for(self.config["seed"], state.job.condition.id, state.job.index, step)
                    queries.append((connection, obs, language, seed))
                    state.query_steps.append(step)
                else:
                    if state.paths:
                        save_paths(value.path, state.paths)
                    value = replace(value, query_steps=tuple(state.query_steps))
                    completed.append(value)
                    active.pop(connection)
                    start(connection)
            batch_size = config["inference_batch_size"]
            for start_index in range(0, len(queries), batch_size):
                batch = queries[start_index : start_index + batch_size]
                results = self.policy.predict([row[1:] for row in batch], stochastic=stochastic)
                for (connection, *_), (actions, path) in zip(batch, results, strict=True):
                    if path is not None:
                        active[connection].paths.append(path)
                    connection.send(actions[:config["execute_steps"]])
        return sorted(completed, key=lambda episode: str(episode.path))
