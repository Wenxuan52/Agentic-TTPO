<div align="center">
  <h1><img src="docs/media/readme-cover.webp" width="1154" alt="Agentic TTPO"></h1>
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

## Data Source

The public release contains experiment configs and checkpoint downloads. [Agentic TTPO on Hugging Face](https://huggingface.co/datasets/BruceYuan/Agentic-TTPO)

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
