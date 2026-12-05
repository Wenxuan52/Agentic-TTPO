<div align="center">
  <h1>Agentic TTPO</h1>
  <p>Agentic Test-Time Policy Optimization for Robot Learning</p>
  <p>
    <a href="https://arxiv.org/abs/2612.05579"><img alt="Read the paper" src="https://img.shields.io/badge/Paper-arXiv-9f2440?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
    <a href="https://agentic-ttpo.github.io/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-287b9e?style=flat"></a>
  </p>
  <img src="docs/media/workflow.gif" width="1154" alt="The policy rolls out in a simulator, the agent edits failed chunks, and the rubric supplies feedback for policy optimization">
</div>

Agentic TTPO improves robot policies with local corrections found by a general-purpose agent. The agent edits a short segment of a failed rollout in simulation, and the policy resumes execution. A rubric selects successful rollouts for training so the updated policy can run on its own.

## Environment setup

Install uv and create a virtual environment from the repository root. The Fast-WAM example uses Python 3.10. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv venv --python 3.10
```

Install the recipe's simulator and model dependencies into `.venv`, set its checkpoint and data paths, and sign in to the search agent's CLI. [Runtime setup](docs/runtime.md)

```sh
uv pip install -e .
```

## Training

Start the Fast-WAM recipe on LIBERO-Plus with two GPUs.

```sh
uv run --no-sync torchrun --standalone --nproc-per-node=2 \
  -m agentic_ttpo.cli train --benchmark libero-plus --model fastwam
```

## Data and search

Each round generates rollouts from the benchmark's initial conditions. The default training recipe uses successful original rollouts and refinements accepted by the rubric.

| Experiment | Starting checkpoint | Rollout data |
| --- | --- | --- |
| LIBERO-Plus · Fast-WAM | [`libero_uncond_2cam224.pt`][fastwam] | [All variants of the selected LIBERO-Plus suite][libero-plus] |
| LIBERO-Plus · π₀.₅ | [OpenPI `pi05_libero`][pi05-libero] · [Normalization assets][pi05-assets] | [All variants of the selected LIBERO-Plus suite][libero-plus] · [Spatial, Object, and Long rollout archive][pi05-rollouts] |
| RoboCasa · π₀.₅ (main and KL ablation) | [`pi05-robocasa-H50`][robocasa-h50] | [Fixed 200-condition panel and scene records][experiment-backup] · [Rollout archive][robocasa-rollouts] |
| RoboTwin 2.0 Randomized · π₀.₅ | [RoboTwin π₀.₅ recipe checkpoint][pi05-robotwin] | Fixed 400-condition panel described in Appendix D.4 · [Simulator assets][robotwin-assets] |

- The expert baseline starts from the same Fast-WAM checkpoint and uses the [four-suite LIBERO-Plus demonstrations][expert-data].
- Search scaling uses the Fast-WAM checkpoint on the fixed 200-condition LIBERO-Plus panel. [Panel backup][experiment-backup] · [Search config](configs/experiments/search-scaling.yaml)

[fastwam]: https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705
[libero-plus]: https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/dd2bd61b7d9a6fef1abc52d606e983b41886a149
[pi05-libero]: https://huggingface.co/datasets/BruceYuan/rollout-records-71091fbc/blob/c568aca197e43acb60e094a0fdeca48e97941649/files/agenticrl/harnesses/libero_plus_pi05/policy_assets/pi05_libero/model.safetensors
[pi05-assets]: https://huggingface.co/datasets/BruceYuan/rollout-records-71091fbc/blob/c568aca197e43acb60e094a0fdeca48e97941649/archives/conditions-001.tar
[pi05-rollouts]: https://huggingface.co/datasets/BruceYuan/rollout-records-71091fbc/tree/c568aca197e43acb60e094a0fdeca48e97941649/archives
[robocasa-h50]: https://huggingface.co/DAVIAN-Robotics/pi05-robocasa-H50/tree/7797df709e41f6bd632ed24eaa06fe2ab79cb2cf
[robocasa-rollouts]: https://huggingface.co/datasets/BruceYuan/agenticrl-research-core/blob/dd6b268753cc4568f8ea2014b602b40e56847ea4/migration/astra-prior-ab-20261128/archives/robocasa-trajectories.tar.zst
[experiment-backup]: https://huggingface.co/datasets/BruceYuan/agenticrl-research-core/tree/dd6b268753cc4568f8ea2014b602b40e56847ea4/snapshots/20261124T050613Z_core
[pi05-robotwin]: https://huggingface.co/motus-robotics/pi0.5_robotwin2/tree/effc6e1a99bd4d0edf9447e8ba313def67649cfe
[robotwin-assets]: https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186
[expert-data]: https://huggingface.co/datasets/Sylvest/libero_plus_data_4suite/tree/1a0f5c97a96e4187fbe52331b9a484f21d244bb2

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
