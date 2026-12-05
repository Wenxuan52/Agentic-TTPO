"""Thin bindings to the pinned simulators. Rollout and edit scheduling live elsewhere."""

import hashlib
import json
import os

import numpy as np

from agentic_ttpo.config import add_source, require_path

LIBERO_KEYS = (
    "agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
    "robot0_eef_quat", "robot0_gripper_qpos",
)


class LiberoPlus:
    def __init__(self, recipe, condition, scratch):
        """Load the standalone LIBERO-Plus scene for a fixed condition."""
        add_source(recipe["runtime"], "benchmark.runtime")
        os.environ["AGENTICRL_NATIVE"] = str(require_path(recipe["native"], "benchmark.native"))
        os.environ["AGENTICRL_ASSETS"] = str(require_path(recipe["assets"], "benchmark.assets"))
        os.environ["AGENTICRL_DATA"] = str(scratch)
        from agenticrl_fastwam.envs.native import export_scene
        from agenticrl_fastwam.envs.standalone import StandaloneEnv

        self.row = condition.metadata
        self.env = StandaloneEnv(export_scene(self.row), images=True)
        self.language = condition.language
        self.verify_native = recipe.get("verify_native", True)

    def observe(self):
        """Read the current camera and end-effector observations."""
        return self._view(self.env.observe())

    @staticmethod
    def _view(raw):
        """Copy the LIBERO-Plus observation fields used by the policy."""
        return {key: np.array(raw[key], copy=True) for key in LIBERO_KEYS}

    def step(self, action):
        """Apply one action and report the standalone success flag."""
        raw, _, success, _ = self.env.step(action)
        return self._view(raw), bool(success), False

    def close(self):
        """Release the LIBERO-Plus simulator."""
        self.env.close()

    def rubric(self, actions, success):
        """Report standalone success and verify native replay when enabled."""
        report = {"standalone_success": bool(success)}
        if self.verify_native and len(actions):
            from agenticrl_fastwam.envs.native import replay_native

            native = replay_native(self.row, actions)
            report["native_success"] = bool(native["success"])
            if native["success"] != success or (success and native["steps"] != len(actions)):
                raise ValueError("LIBERO-Plus standalone/native rubric mismatch")
        return report

    def local_program(self, commands, original, start, budget, append, model_name):
        """Run the proposed local controller program within its step budget."""
        from agenticrl_fastwam.refine.controls import StyleRobot
        from agenticrl_fastwam.refine.robot import EpisodeFinished

        class Record:
            def step(self, action, obs, success):
                """Append a controller action and its resulting observation."""
                append(action, LiberoPlus._view(obs), bool(success))

        controller = {"model_type": model_name} if model_name != "fastwam" else {}
        robot = StyleRobot(self.env, Record(), budget, original, **controller)
        robot.gripper = float(original[start - 1, 6]) if start else 0.0
        try:
            for command in commands:
                name = command["op"]
                args = {key: value for key, value in command.items() if key != "op"}
                if name == "replay":
                    args["end"] = min(args["end"], args["start"] + budget - len(robot.actions))
                else:
                    args["steps"] = min(args["steps"], budget - len(robot.actions))
                getattr(robot, name)(**args)
        except EpisodeFinished:
            return
        if len(robot.actions) != budget:
            raise ValueError(f"Local program executed {len(robot.actions)} of {budget} actions")


class RoboCasa:
    def __init__(self, recipe, condition, scratch):
        """Restore the fixed RoboCasa scene and observation adapter."""
        add_source(recipe["runtime"], "benchmark.runtime")
        add_source(recipe["source"], "benchmark.source")
        from environment import StandaloneEnv
        from rpc.run_remote_robocasa_collect import prepare_observation

        root = require_path(recipe["states"], "benchmark.states")
        bundle = (root / condition.id).resolve()
        if not bundle.is_relative_to(root):
            raise ValueError("Invalid RoboCasa fixed-state path")
        self.env = StandaloneEnv(bundle)
        self.language = self.env.meta["language"]
        self.prepare = prepare_observation

    def _view(self, raw):
        """Convert a RoboCasa observation to arrays for the policy."""
        return {key: np.asarray(value).copy() for key, value in self.prepare(raw, True).items()
                if isinstance(value, (np.ndarray, np.number))}

    def observe(self):
        """Read the current RoboCasa policy observation."""
        return self._view(self.env.observe())

    def step(self, action):
        """Apply one RoboCasa action and report success and termination."""
        raw, reward, done, info = self.env.step(action)
        return self._view(raw), bool(reward), bool(done)

    def close(self):
        """Release the RoboCasa simulator."""
        self.env.close()

    def rubric(self, actions, success):
        """Record the RoboCasa standalone success flag."""
        return {"standalone_success": bool(success)}


class RoboTwin:
    def __init__(self, recipe, condition, scratch):
        """Reset the randomized RoboTwin task at its recorded seed."""
        runtime = add_source(recipe["runtime"], "benchmark.runtime")
        root = add_source(recipe["source"], "benchmark.source")
        add_source(runtime / "vigar/source", "RoboTwin runtime adapter")
        from recipes.simulation.robotwin.common.environment import make_environment, task_arguments

        os.chdir(root)
        row = condition.metadata
        self.env = make_environment(condition.task, task_arguments(root, condition.task, "demo_randomized"), row["seed"])
        expected = row.get("initial_positions_sha256")
        if expected and _position_signature(self.env) != expected:
            self.close()
            raise ValueError(f"RoboTwin initial state changed for {condition.id}")
        self.language = condition.language
        self.env.set_instruction(instruction=self.language)

    def observe(self):
        """Read three RGB views and the current joint state."""
        raw = self.env.get_obs()
        return {
            **{f"{key}_camera": np.asarray(raw["observation"][f"{key}_camera"]["rgb"]).copy()
               for key in ("head", "left", "right")},
            "state": np.asarray(raw["joint_action"]["vector"], dtype=np.float32).copy(),
        }

    def step(self, action):
        """Apply a joint command and report success and the step limit."""
        self.env.take_action(action, action_type="qpos")
        return self.observe(), bool(self.env.eval_success), self.env.take_action_cnt >= self.env.step_lim

    def close(self):
        """Release the RoboTwin simulator and its caches."""
        self.env.close_env(clear_cache=True)

    def rubric(self, actions, success):
        """Record the RoboTwin standalone success flag."""
        return {"standalone_success": bool(success)}


def _position_signature(env):
    # Match the fixed randomized manifest's rounded SAPIEN actor poses.
    """Hash the rounded actor poses and articulation states."""
    def pose(obj):
        """Return rounded position and quaternion coordinates."""
        value = obj.get_pose() if hasattr(obj, "get_pose") else obj.pose
        return [np.round(value.p, 6).tolist(), np.round(value.q, 6).tolist()]

    physical = {
        "actors": [(actor.name, pose(actor)) for actor in env.scene.get_all_actors()],
        "articulations": [(actor.name, pose(actor), np.round(actor.get_qpos(), 6).tolist())
                          for actor in env.scene.get_all_articulations()],
    }
    encoded = json.dumps(physical, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


ENVIRONMENTS = {"libero-plus": LiberoPlus, "robocasa": RoboCasa, "robotwin-randomized": RoboTwin}
