"""The training, evaluation and configuration entry point."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import distributed as dist

from agentic_ttpo import config as recipes
from agentic_ttpo.algorithms.flow_grpo import uses_grouped_rollouts
from agentic_ttpo.data import conditions, json_write
from agentic_ttpo.distributed import Ranks
from agentic_ttpo.train import evaluate, train


def main(argv=None):
    """Resolve an experiment recipe and run its command."""
    parser = argparse.ArgumentParser(prog="agentic-ttpo", description="Train or evaluate a robot flow policy.")
    parser.add_argument("command", choices=("train", "evaluate", "search", "config"))
    parser.add_argument("--benchmark", required=True, choices=sorted({name for name, _ in recipes.RECIPES}))
    parser.add_argument("--model", required=True, choices=sorted({name for _, name in recipes.RECIPES}))
    parser.add_argument("--failure-sample-weight", choices=("zero", "negative"))
    parser.add_argument("--backend", choices=("ddp", "deepspeed", "fsdp"))
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--agent-model", help="Agent model identifier or configured display name")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--suite", choices=("all", "spatial", "object", "goal", "long"))
    parser.add_argument("--limit", type=int, help="Use the first N fixed conditions for a short run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Start from a published checkpoint.pt")
    parser.add_argument("--config-dir", default=Path("configs"), type=Path)
    parser.add_argument("-c", "--config", action="append", default=[], type=Path, help="Add a YAML overlay")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    switches = {
        "flow_grpo.failure_sample_weight": args.failure_sample_weight,
        "train.backend": args.backend, "rounds": args.rounds,
        "benchmark.suite": args.suite, "agent.model": args.agent_model,
        "agent.reasoning_effort": args.reasoning_effort,
    }
    overrides = [f"{key}={value}" for key, value in switches.items() if value is not None]
    config = recipes.load(args.config_dir, args.benchmark, args.model, args.config, [*args.set, *overrides])
    if args.command == "config":
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return
    output = (args.output or Path(config["output"])).resolve()
    checkpoint = recipes.require_path(str(args.checkpoint), "--checkpoint") if args.checkpoint else None
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run_rollouts = (args.command != "train" or uses_grouped_rollouts(config)
                    or bool(set(config["data"]["train_on"]) & {"original", "refined"}))
    cases = conditions(config, args.limit) if run_rollouts else []
    ranks = Ranks.connect()
    torch.manual_seed(config["seed"] + ranks.rank)
    try:
        if ranks.rank == 0:
            output.mkdir(parents=True)
            json_write(output / "config.json", {
                **config, "world_size": ranks.size, "condition_limit": args.limit,
                "manifest_sha256": hashlib.sha256(Path(config["benchmark"]["manifest"]).read_bytes()).hexdigest()
                if cases else None,
                "starting_checkpoint": str(checkpoint) if checkpoint else None,
            })
        ranks.barrier()
        if args.command == "train":
            train(config, cases, ranks, output, checkpoint)
        else:
            evaluate(config, cases, ranks, output, checkpoint, search=args.command == "search")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
