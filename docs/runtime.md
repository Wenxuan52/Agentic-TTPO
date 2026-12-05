# Runtime setup

Each recipe uses the native simulator and model library for its setting. Install this repository inside that Python environment. Select assets by setting the environment variables in the recipe or by overriding the corresponding YAML keys. The CLI resolves paths at launch and records the resolved recipe alongside its outputs.

Install the `deepspeed` extra for ZeRO-2. The two-A800 Fast-WAM short test uses `--set train.cpu_offload=true`. CPU optimizer offload uses DeepSpeed CPU AdamW. If the extension builds on first use, the environment needs a C++ compiler, Ninja, and development headers matching the Python interpreter.

## LIBERO-Plus

Use the Fast-WAM source and the LIBERO-Plus harness from the pinned [experiment source backup](https://huggingface.co/datasets/BruceYuan/agenticrl-research-core/tree/5b1d26256c9a579df3afa64d2a5b68bafb14aa0e/migration/20261203T110348Z-fastwam-libero-plus-source). The archive includes an `agenticrl_fastwam` source tree, its pinned Python requirements, and the Fast-WAM and native benchmark source. Restore the LIBERO-Plus `bddl_files`, `init_files`, and object assets used by the selected initial-condition manifest. The harness uses MuJoCo with EGL and the ImageMagick Wand library required by LIBERO-Plus. Enable GPU graphics and rendering support in the simulator environment. Set `NUMBA_CACHE_DIR` to a writable run directory when the simulator's Python environment is on a read-only mount.

Point `TTPO_FASTWAM_SOURCE` at the runnable experiment checkout. When using a fresh extraction of the pinned backup, restore the two Hugging Face import aliases removed during archival sanitization. Apply the [archive patch](fastwam-archive-imports.patch) from the root of this repository.

```sh
git -C "$TTPO_FASTWAM_SOURCE" apply --unidiff-zero --check "$PWD/docs/fastwam-archive-imports.patch"
git -C "$TTPO_FASTWAM_SOURCE" apply --unidiff-zero "$PWD/docs/fastwam-archive-imports.patch"
```

| Variable | Value |
| --- | --- |
| `TTPO_LIBERO_MANIFEST` | Per-suite JSONL initial-condition manifest |
| `TTPO_LIBERO_RUNTIME` | Root of the experiment's `agenticrl_fastwam` Python package |
| `TTPO_LIBERO_NATIVE` | Native checkout containing `libero/libero` |
| `TTPO_LIBERO_ASSETS` | LIBERO-Plus object assets |
| `TTPO_FASTWAM_SOURCE` | Fast-WAM checkout containing `configs/sim_libero.yaml` |
| `TTPO_FASTWAM_CHECKPOINT` | `libero_uncond_2cam224.pt` with its dataset statistics JSON in the same directory |
| `DIFFSYNTH_MODEL_BASE_PATH` | Wan VAE, frozen text encoder, and tokenizer asset directory |
| `TTPO_FASTWAM_TEXT_CACHE` | Optional directory of archived prompt embeddings covering every task instruction |
| `TTPO_OPENPI_SOURCE` | OpenPI checkout pinned at `215abfb217dbac7d5f1273282331b9b1866c0479` for LIBERO-Plus |
| `TTPO_PI05_LIBERO_CHECKPOINT` | LIBERO π₀.₅ PyTorch checkpoint |
| `TTPO_PI05_LIBERO_NORM_STATS` | OpenPI LIBERO normalization JSON from the policy assets |
| `TTPO_PI05_TOKENIZER` | PaliGemma SentencePiece tokenizer |

For π₀.₅, use the full-suite runtime whose `RepairRobot` accepts `model_type`. It preserves the π₀.₅ action conventions when replaying parent actions. Use the checkpoint's recorded OpenPI solver settings when loading an archived round checkpoint. Apply OpenPI's Transformers patches in its own Python environment and install its JAX/Flax preprocessing dependencies. Keep JAX on the CPU with `JAX_PLATFORMS=cpu`. Convert JAX-only weights into the native OpenPI PyTorch format before launching training. The procedure is in the [OpenPI repository](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479).

`TTPO_LIBERO_EXPERT_DATA` can point to a single suite's LeRobot v2.1 dataset root for a single-suite run, or to a parent containing the extracted suite directories. The optional `expert` extra installs the video and Parquet readers. The recipe pins the [four-suite dataset](https://huggingface.co/datasets/Sylvest/libero_plus_data_4suite/tree/1a0f5c9).

## RoboCasa

Set `TTPO_ROBOCASA_MANIFEST` to the 200-condition panel and `TTPO_ROBOCASA_FIXED_STATES` to the archived standalone state bundles keyed by episode ID. Each bundle supplies the compiled MuJoCo scene, controller state, and task predicate configuration. Set `TTPO_ROBOCASA_SOURCE` to the archived experiment's `source_v1` directory and `TTPO_ROBOCASA_RUNTIME` to the Spotter source. Use the matching archived RoboCasa, robosuite, and MuJoCo 3.2.6 environment. The selected source is listed in the [backup manifest](https://huggingface.co/datasets/BruceYuan/agenticrl-research-core/blob/5b1d26256c9a579df3afa64d2a5b68bafb14aa0e/snapshots/20261121T135156Z_harness/manifest.jsonl).

Set `TTPO_ROBOCASA_LEROBOT_SOURCE` to the matching LeRobot checkout. Point `TTPO_PI05_ROBOCASA_CHECKPOINT` at the public H50 checkpoint and `TTPO_PI05_ROBOCASA_TOKENIZER` at the local PaliGemma tokenizer directory referenced by its processor config. An existing fine-tuned `model.safetensors` can use the H50 preprocessing assets by setting `policy.base` to the base checkpoint directory. [RoboCasa H50 checkpoint](https://huggingface.co/DAVIAN-Robotics/pi05-robocasa-H50/tree/7797df709e41f6bd632ed24eaa06fe2ab79cb2cf).

## RoboTwin 2.0

Set `TTPO_ROBOTWIN_MANIFEST` to the fixed 400-case randomized panel. Keep its task names, seeds, instructions, and step limits. Point `TTPO_ROBOTWIN_SIM_SOURCE` at the simulator checkout and `TTPO_ROBOTWIN_RUNTIME` at the archived ViGAR source root, which provides the simulator reset adapter. The `demo_randomized` profile uses ALOHA AgileX and requires the `embodiments`, `objects`, and `background_texture/unseen` asset directories. [Archived RoboTwin and runtime source](https://huggingface.co/datasets/BruceYuan/agenticrl-research-core/tree/5b1d26256c9a579df3afa64d2a5b68bafb14aa0e/robotwin/source-archives/20261126) · [Pinned RoboTwin assets](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186) · [Official asset instructions](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).

RoboTwin rollout workers inherit the CUDA device of their policy rank through `CUDA_VISIBLE_DEVICES`. The native CuRobo planner can therefore use its default local device on each worker. Use NumPy 1.26.4 with the archived SAPIEN 3.0.0b1 and MPlib 0.2.1 combination. Build CuRobo for the installed PyTorch and target GPU architecture, and run `python script/update_embodiment_config_path.py` from the archived simulator root after extracting the assets. Enable NVIDIA compute, utility, and graphics capabilities when running the simulator in a container. [CuRobo v0.7.6](https://github.com/NVlabs/curobo/tree/2fbffc35225398cf9d5f382804faa9de2608753b) · [RoboTwin container setup](https://robotwin-platform.github.io/doc/usage/robotwin-install.html#11-additional-requirements-for-docker).

For this recipe, use the RoboTwin OpenPI checkout in `TTPO_OPENPI_SOURCE`. Its PyTorch model uses Transformers 4.53.2 with the checkout's `transformers_replace` patches and the checkout's pinned LeRobot revision for its dataset imports. For offline preprocessing, copy `paligemma_tokenizer.model` into `big_vision/` under `OPENPI_DATA_HOME`. Set `TTPO_PI05_ROBOTWIN_CHECKPOINT` to the π₀.₅ ALOHA checkpoint directory with PyTorch weights and the matching normalization assets. The default config is `pi05_aloha_full_base`. Set `policy.openpi_config` and, when needed, `policy.assets_id` to match the checkpoint. [LeRobot dependency](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2) · [RoboTwin π₀.₅ checkpoint](https://huggingface.co/motus-robotics/pi0.5_robotwin2/tree/effc6e1a99bd4d0edf9447e8ba313def67649cfe).

## Agent and episode formats

The agent registry selects Codex for GPT models and Claude Code for `claude-*` models. The chosen model and reasoning effort are sent on every attempt. Use an authenticated CLI and an effort level supported by the selected model. Claude Code receives access to the evidence images directory. [Claude Code CLI reference](https://code.claude.com/docs/en/cli-reference).

For another provider, set `agent.command` to an argument list. The command reads the prompt on stdin and writes one JSON proposal to stdout or the `{output}` file. Available placeholders are `{model}`, `{reasoning_effort}`, `{output}`, `{images}`, and `{evidence_dir}`.

LIBERO-Plus proposals use the simulator's local move, grip, wait, and replay primitives. RoboCasa and RoboTwin proposals supply native action arrays. Every candidate reuses the recorded prefix, changes one bounded action segment, and resumes the same frozen policy. The result JSON records its rubric, attempted interval, and admission result.

A preprocessed expert manifest uses `format: episode-h5`. Each row records `id`, `path`, `task`, and `language`. The HDF5 file contains `actions` and an `observations` group with one array per observation field. Each observation array contains one more entry than the action array. Use the field names emitted by the corresponding benchmark binding.

Training outputs contain the resolved recipe, original and candidate trajectories, round metrics, and a policy-only checkpoint. Each round starts a fresh AdamW optimizer. Under Flow-GRPO, the denoising trace records the frozen policy's log probabilities and velocities. A policy-only checkpoint can seed a new run with `--checkpoint`.
