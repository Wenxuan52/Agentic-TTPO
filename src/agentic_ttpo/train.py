"""Round orchestration shared by SFT and Flow-GRPO."""

import gc
from collections import Counter

import torch

from agentic_ttpo import agent
from agentic_ttpo.algorithms import flow_grpo, sft
from agentic_ttpo.data import expert_episodes, json_write, load_transition, seed_for
from agentic_ttpo.distributed import Learner, global_batches
from agentic_ttpo.policies import load_policy
from agentic_ttpo.rollout import Rollout, RolloutPool


def _summary(episodes, accepted_at):
    stats = {
        "rollouts": len(episodes),
        "successes": sum(episode.reward for episode in episodes),
    }
    if episodes:
        stats["success_rate"] = stats["successes"] / stats["rollouts"]
    if accepted_at:
        stats["refined_successes"] = len(accepted_at)
    return stats


def _collect(policy, config, cases, ranks, output, *, search=False, evaluation=False):
    stochastic = config["algorithm"] == "flow-grpo" and not evaluation
    count = config["flow_grpo"]["group_size"] if stochastic else 1
    source = "evaluation" if evaluation else "original"
    directory = output / "original"
    jobs = [
        Rollout(case, index, directory / f"{seed_for(case.id):014x}-{index}.h5", source=source)
        for case in cases[ranks.rank :: ranks.size] for index in range(count)
    ]
    with RolloutPool(config, policy) as pool:
        original = pool.collect(jobs, stochastic=stochastic)
        refined, accepted_at = agent.refine(pool, original, config, output / "search") if search else ([], {})
    return ranks.gather(original), ranks.gather(refined), dict(ranks.gather(list(accepted_at.items())))


def evaluate(config, cases, ranks, output, checkpoint=None, *, search=False):
    if search and config["algorithm"] == "flow-grpo":
        raise ValueError("Search scaling uses one deterministic-sampler rollout per condition")
    policy = load_policy(config, ranks.device, checkpoint)
    original, _, accepted_at = _collect(policy, config, cases, ranks, output, search=search, evaluation=not search)
    if ranks.rank == 0:
        result = _summary(original, accepted_at)
        if search:
            depths = config["agent"].get("evaluation_depths", [config["agent"]["attempts"]])
            result["assisted_success_rate"] = {
                depth: (result["successes"] + sum(attempt <= depth for attempt in accepted_at.values())) / len(original)
                for depth in depths
            }
        result["episodes"] = [{"condition": ep.condition.id, "task": ep.condition.task,
                               "reward": ep.reward, "steps": ep.length, "rubric": ep.rubric}
                              for ep in original]
        json_write(output / "evaluation.json", result)
        print({key: value for key, value in result.items() if key != "episodes"}, flush=True)


def train(config, cases, ranks, output, checkpoint=None):
    stochastic = config["algorithm"] == "flow-grpo"
    settings = config["train"]
    expert = []
    if not stochastic and "expert" in config["data"]["train_on"]:
        expert = ranks.gather(expert_episodes(config, output / "expert", ranks))
    if "refined" not in config["data"]["train_on"] and config["agent"]["enabled"] and not stochastic:
        raise ValueError("Enable the refined data source or disable the agent")
    for number in range(1, config["rounds"] + 1):
        directory = output / f"round-{number:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        policy = load_policy(config, ranks.device, checkpoint)
        originals, refined, accepted_at = [], [], {}
        if cases:
            originals, refined, accepted_at = _collect(
                policy, config, cases, ranks, directory, search=not stochastic and config["agent"]["enabled"],
            )
        corpus = originals + refined + expert
        policy.prepare_languages({episode.language for episode in corpus if episode.length})
        if stochastic:
            items, masses = flow_grpo.training_items(originals, config)
            objective, load_item = flow_grpo.objective, load_transition
        else:
            items, masses, load_item = sft.prepare(policy, corpus, config, directory, ranks, config["seed"] + number)
            objective = sft.objective
        if not items:
            raise RuntimeError(f"Round {number} has no eligible training samples")

        policy.train(not stochastic)
        # The old policy stays frozen in the recorded likelihoods or reference targets.
        policy.clear_rollout_caches()
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        learner = Learner(policy, objective, config, ranks)
        updates, losses = 0, []
        for epoch in range(settings["epochs"]):
            batches = global_batches(items, masses, settings["global_batch_size"],
                                     seed_for(config["seed"], number, epoch), ranks)
            for slots in batches:
                loss = learner.update(slots, load_item)
                updates += 1
                losses.append(loss)
                if ranks.rank == 0:
                    print(f"round={number} epoch={epoch + 1} update={updates} loss={loss:.6g}", flush=True)
                if settings["max_updates"] is not None and updates >= settings["max_updates"]:
                    break
            if settings["max_updates"] is not None and updates >= settings["max_updates"]:
                break
        if settings["save_checkpoints"]:
            checkpoint = learner.save(directory)
        if ranks.rank == 0:
            report = {
                **_summary(originals, accepted_at),
                "round": number, "algorithm": config["algorithm"],
                "backend": settings["backend"], "world_size": ranks.size, "updates": updates,
                "training_items": len(items),
                "successes_by_source": dict(Counter(ep.source for ep in corpus if ep.reward)),
                "first_loss": losses[0], "last_loss": losses[-1],
                "checkpoint": str(checkpoint) if settings["save_checkpoints"] else None,
            }
            json_write(directory / "summary.json", report)
        ranks.barrier()
        del learner, policy, load_item
        gc.collect()
        if ranks.device.type == "cuda":
            torch.cuda.empty_cache()
