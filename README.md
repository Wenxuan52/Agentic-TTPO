<div align="center">
  <h1>Agentic TTPO</h1>
  <p>Agentic Test-Time Policy Optimization for Robot Learning</p>
  <p>
    <a href="https://arxiv.org/abs/2612.05579"><img alt="Read the paper" src="https://img.shields.io/badge/Paper-arXiv-9f2440?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
    <a href="https://agentic-ttpo.github.io/"><img alt="Explore the project page" src="https://img.shields.io/badge/Project-Interactive%20demo-287b9e?style=flat"></a>
  </p>
  <img src="docs/media/workflow.gif" width="1154" alt="The policy rolls out in a simulator, the agent edits failed chunks, and the rubric supplies feedback for policy optimization">
</div>

Agentic TTPO improves a robot policy using an agent's search over local trajectory edits. In each round, a frozen policy generates rollouts. The agent proposes a 32-step edit for a failed rollout, the simulator replays its prefix and runs the edit, and the policy resumes execution. The rubric evaluates the result. The updated policy can run on its own at deployment.

## Run an experiment

Install the code inside the simulator and model environment for your recipe. See the pinned sources, assets, and condition manifests in [Runtime setup](docs/runtime.md).

```sh
python -m pip install -e .

agentic-ttpo config --benchmark libero-plus --model fastwam --suite spatial

torchrun --standalone --nproc-per-node=4 -m agentic_ttpo.cli train \
  --benchmark libero-plus --model fastwam --suite spatial \
  --failure-sample-weight zero --backend fsdp --rounds 5 \
  --agent-model "GPT-6.1 Sol" --reasoning-effort xhigh \
  --output runs/fastwam-spatial
```

Use `evaluate` for independent policy rollouts or `search` for agent-assisted evaluation. Pass a round's `checkpoint.pt` with `--checkpoint`. Add YAML overlays with `--config`, or set an individual value such as `--set train.max_updates=1`. A short rollout check can use `--limit 2` and `--set benchmark.max_steps=10`.

| Benchmark | Policy | Conditions per round | Predicted / executed actions | Epochs | Window / stride | Global batch | Reference weight |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Plus | Fast-WAM | Full suite | 32 / 10 | 2 | 32 / 10 | 72 | 0.10 |
| LIBERO-Plus | π₀.₅ | Full suite | 10 / 5 | 2 | 10 / 10 | 72 | 0.10 |
| RoboCasa | π₀.₅ | 200 | 50 / 25 | 20 | 50 / 25 | 16 | 0.01 |
| RoboTwin 2.0, randomized | π₀.₅ | 400 | 50 / 25 | 20 | 50 / 25 | 16 | 0.01 |

The default recipes use five rounds, four agent attempts, AdamW at $10^{-6}$, and gradient clipping at 1. LIBERO-Plus runs one selected suite at a time. The four suite sizes are 2,402 Spatial, 2,518 Object, 2,591 Goal, and 2,519 Long. Use `--backend deepspeed` for ZeRO-2 or `--backend ddp` for replicated updates. The global batch must divide evenly across ranks and microbatches.

### Flow-GRPO

Set `flow_grpo.failure_sample_weight` in a recipe or pass `--failure-sample-weight` to select the training objective. [Flow-GRPO implementation](src/agentic_ttpo/algorithms/flow_grpo.py)

- `zero` gives failures zero weight. Flow matching uses successful original rollouts, accepted edits, and selected expert demonstrations. Edited actions and their corresponding Fast-WAM video intervals receive 5× weight.
- `negative` computes signed advantages within groups of stochastic rollouts from the same initial state. Each denoising transition uses the clipped likelihood ratio and analytic KL in Equations (5)–(9).

### Data and search

The configs contain four model and benchmark recipes, agent settings, and experiment overlays. The LIBERO-Plus expert baseline uses `configs/experiments/libero-expert.yaml`. In `zero` mode, `data.train_on` selects successful episode sources and `data.limits` sets their sample counts. Set search depth with `agent.attempts` and model effort with `agent.reasoning_effort`. [Configs](configs)

`configs/experiments/search-scaling.yaml` runs the fixed 200-condition panel at depths 1, 2, 4, 8, and 16. It evaluates each successful edit against the matched control from the same anchor.

## Code layout

| Path | Responsibility |
| --- | --- |
| `configs/` | Experiment and agent settings |
| `src/agentic_ttpo/algorithms/flow_grpo.py` | Flow-GRPO sampling, sample weighting, and objectives |
| `src/agentic_ttpo/rollout.py` and `benchmarks.py` | One simulator worker pool and its benchmark bindings |
| `src/agentic_ttpo/policies.py` | Fast-WAM and π₀.₅ preprocessing, inference, and training interfaces |
| `src/agentic_ttpo/agent.py` and `data.py` | Local edit search and episode data |
| `src/agentic_ttpo/train.py` and `distributed.py` | Round loop, global batches, optimizer backends, and policy checkpoints |

## Citation

```bibtex
@article{yuan2026agentic,
  title = {Agentic Hill Climbing: Test-Time Policy Optimization for Robot Learning},
  author = {Yuan, Wenxuan and Wang, Haoyu and Yang, Yiming and Tang, Xiaohang
            and Sun, Zhuo and Cheng, Xiaoyuan},
  journal = {arXiv preprint arXiv:2612.05579},
  year = {2026}
}
```

[Contributing](CONTRIBUTING.md) · [MIT License](LICENSE)
