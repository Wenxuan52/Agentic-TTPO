"""Model-specific preprocessing and velocity calls behind a shared action sampler."""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import default_collate

from agentic_ttpo.algorithms.flow_grpo import diffusion_profile, sample_path, time_grid
from agentic_ttpo.config import add_source, require_path


def to_device(tree, device, *, floating_dtype=None):
    """Move tensors in a mapping to the requested device and dtype."""
    if isinstance(tree, dict):
        return {key: to_device(value, device, floating_dtype=floating_dtype) for key, value in tree.items()}
    if isinstance(tree, torch.Tensor):
        dtype = floating_dtype if tree.is_floating_point() else None
        return tree.to(device=device, dtype=dtype)
    return tree


class FlowPolicy(torch.nn.Module):
    video_frames = 0
    video_stride = 0

    def __init__(self, config, device):
        """Set policy dimensions, sampler settings, and compute precision."""
        super().__init__()
        self.settings = config["policy"]
        self.device = torch.device(device)
        self.horizon = self.settings["horizon"]
        self.action_dim = self.settings["action_dim"]
        self.native_dim = self.settings.get("native_action_dim", 7)
        self.sde_scale = config["flow_grpo"]["diffusion_scale"]
        self.bf16 = config["train"]["precision"] == "bf16" and self.device.type == "cuda"

    def autocast(self):
        """Create the policy's mixed-precision context."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    @torch.no_grad()
    def predict(self, requests, *, stochastic):
        """Denoise action chunks for a batch of seeded policy requests."""
        observations, languages, seeds = zip(*requests, strict=True)
        random = [torch.Generator().manual_seed(seed) for seed in seeds]

        def noise_like(x):
            """Draw one seeded noise tensor per policy request."""
            return torch.stack([torch.randn(x.shape[1:], generator=g) for g in random]).to(x.device)

        init = torch.empty((len(seeds), self.horizon, self.action_dim), device=self.device)
        latent = noise_like(init)
        schedule = time_grid(self.settings["denoise_steps"], self.settings["time_shift"], device=self.device)
        with self.autocast():
            context = self.prepare(observations, languages)
            cache = self.prepare_flow(context)

            def velocity(x, t):
                """Evaluate the cached model at a denoising state."""
                return self.velocity(cache, x, t)

            if stochastic:
                sampling = sample_path(velocity, latent, schedule, diffusion_profile(schedule, self.sde_scale), noise_like)
                latent = sampling.action
            else:
                for now, following in zip(schedule[:-1], schedule[1:], strict=True):
                    latent = latent - (now - following) * velocity(latent, now.expand(len(seeds)))
                sampling = None
        actions = self.decode(context, latent)
        common = {"time", "step", "diffusion"}
        paths = [None] * len(seeds)
        if sampling is not None:
            cpu = {name: value.detach().float().cpu() for name, value in vars(sampling).items()}
            paths = [{name: value if name in common else value[index] for name, value in cpu.items()}
                     for index in range(len(seeds))]
        return list(zip(actions, paths, strict=True))

    def prepare_flow(self, context):
        """Return model context for velocity evaluation."""
        return context

    def rollout_velocity(self, context, state, time):
        """Evaluate the denoising velocity in rollout mode."""
        training = self.training
        self.eval()
        try:
            return self.velocity(self.prepare_flow(context), state, time)
        finally:
            # OpenPI's training-time checkpointing disables the attention cache.
            self.train(training)

    def prepare_languages(self, languages):
        """Prepare task language features for the training round."""
        pass

    def clear_rollout_caches(self):
        """Release rollout state before the optimizer step."""
        pass

    def pad(self, actions):
        """Pad an action window with its final action."""
        result = np.repeat(actions[-1:], self.horizon, axis=0)
        result[:len(actions)] = actions
        return result.astype(np.float32)


class FastWAM(FlowPolicy):
    video_frames, video_stride = 9, 4

    def __init__(self, config, device):
        """Load the Fast-WAM checkpoint, runtime, and normalization statistics."""
        super().__init__(config, device)
        recipe = self.settings
        add_source(recipe["runtime"], "policy.runtime")
        os.environ["AGENTICRL_FASTWAM"] = str(require_path(recipe["source"], "policy.source"))
        checkpoint = require_path(recipe["checkpoint"], "policy.checkpoint")
        os.environ["AGENTICRL_WEIGHTS"] = str(checkpoint.parent)
        from agenticrl_fastwam.models import fastwam

        self.api = fastwam
        self.normalizer = fastwam.Normalizer()
        cache = Path(recipe.get("text_cache", "")).expanduser()
        self.text_cache = cache if cache.is_dir() and next(cache.glob("*.pt"), None) else None
        self.text = {}
        self.model = fastwam.load_model(str(device), checkpoint, text_encoder=self.text_cache is None, train=True)
        if not self.bf16:
            self.model.float()
            self.model.torch_dtype = torch.float32

    def _text(self, language):
        """Return cached language embeddings and their attention mask."""
        if language not in self.text:
            if self.text_cache is not None:
                path = self.text_cache / f"{self.api.identity(self.api.PROMPT.format(task=language))}.pt"
                stored = torch.load(path, map_location="cpu", weights_only=True)
                context, mask = stored["context"], stored["context_mask"]
            else:
                with torch.no_grad():
                    context, mask = self.model.encode_prompt(self.api.PROMPT.format(task=language))
            self.text[language] = context[0].cpu(), mask[0].cpu()
        return self.text[language]

    def prepare_languages(self, languages):
        """Cache language features for the round's task instructions."""
        for language in sorted(languages):
            self._text(language)

    def clear_rollout_caches(self):
        """Release the Fast-WAM text encoder after caching task features."""
        self.model.text_encoder = None

    def condition(self, observation, language):
        """Encode a simulator observation and its task instruction."""
        context, mask = self._text(language)
        image = torch.from_numpy(self.api.policy_image(observation)).permute(2, 0, 1)
        proprio = self.normalizer.encode_state(self.api.proprio(observation))
        return {
            "video": (image[:, None].float() * (2 / 255) - 1),
            "proprio": proprio[None],
            "context": context,
            "context_mask": mask,
        }

    def prepare(self, observations, languages, actions=None):
        """Batch Fast-WAM observations and optional action targets."""
        values = [self.condition(obs, lang) for obs, lang in zip(observations, languages, strict=True)]
        batch = to_device(default_collate(values), self.device)
        if actions is not None:
            batch["action"] = self.encode_actions(actions)
        return batch

    def encode_actions(self, actions):
        """Normalize a batch of native action targets."""
        return self.normalizer.encode_action(np.stack(actions)).to(self.device)

    def encode_reference(self, context):
        """Read normalized actions for the reference target."""
        return context["action"]

    def prepare_flow(self, context):
        """Build Fast-WAM's cached context for denoising."""
        with torch.no_grad():
            latent = self.model._encode_video_latents(context["video"])
        dtype = self.model.torch_dtype
        return self.api.prepare_cache(
            self.model, latent, context["context"].to(dtype), context["context_mask"],
            context["proprio"][:, 0].to(dtype),
        )

    def velocity(self, cache, state, time):
        """Evaluate action velocity using the cached Fast-WAM context."""
        return self.api.velocity(self.model, state, time, cache)

    def decode(self, context, actions):
        """Convert normalized action chunks to native commands."""
        return self.normalizer.decode_action(actions)

    def pad(self, actions):
        """Pad Fast-WAM actions with zero motion and the final gripper command."""
        padded = super().pad(actions)
        padded[len(actions):, :-1] = 0
        return padded

    def flow_matching(self, context, items, settings):
        """Compute Fast-WAM's weighted action and video flow losses."""
        episode_losses = []
        self.model.loss_lambda_action = settings["action_weight"]
        self.model.loss_lambda_video = settings["video_weight"]
        # The upstream action+video objective returns a scalar for a sample.
        for index, item in enumerate(items):
            window = {key: value[index:index + 1] for key, value in context.items()}
            frames = np.stack([self.api.policy_image(frame) for frame in item["frames"][1:]])
            future = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].to(self.device).float() * (2 / 255) - 1
            window["video"] = torch.cat((window["video"], future), dim=2)
            count = item["count"]
            window.update(
                action_loss_weights=torch.as_tensor(item["action_weights"], device=self.device)[None],
                video_frame_loss_weights=torch.as_tensor(item["frame_weights"], device=self.device)[None],
                action_is_pad=(torch.arange(self.horizon, device=self.device) >= count)[None],
                image_is_pad=(torch.arange(self.video_frames, device=self.device) * self.video_stride > count)[None],
                mask_action_padding=True,
            )
            total, _ = self.model.training_loss(window)
            episode_losses.append(total)
        return torch.stack(episode_losses)


class Pi05(FlowPolicy):
    def __init__(self, config, device):
        """Load the selected OpenPI or LeRobot policy runtime."""
        super().__init__(config, device)
        recipe = self.settings
        self.implementation = recipe["implementation"]
        checkpoint = require_path(recipe["checkpoint"], "policy.checkpoint")
        if self.implementation == "lerobot":
            add_source(recipe["runtime"], "policy.runtime")
            self._load_lerobot(recipe, checkpoint)
        else:
            root = add_source(recipe["source"], "policy.source")
            client = root / "packages/openpi-client/src"
            if client.is_dir():
                add_source(client, "OpenPI client")
            if self.implementation == "openpi":
                add_source(recipe["runtime"], "policy.runtime")
                self._load_libero(recipe, checkpoint, root, config["rollout"]["execute_steps"])
            else:
                self._load_robotwin(recipe, checkpoint)

    def _load_libero(self, recipe, checkpoint, source, execute_steps):
        """Load the OpenPI checkpoint and LIBERO-Plus processors."""
        os.environ["AGENTICRL_OPENPI"] = str(source)
        from agenticrl_fastwam.models import pi

        pi.activate()
        options = pi.resolve_options("pi05", {
            "norm_stats": str(require_path(recipe["norm_stats"], "policy.norm_stats")),
            "tokenizer": str(require_path(recipe["tokenizer"], "policy.tokenizer")),
            "action_horizon": self.horizon, "num_steps": recipe["denoise_steps"],
        }, Path.cwd())
        model = pi.load_model({
            "model_type": "pi05", "openpi": options,
            "original_weights": str(checkpoint), "replan_steps": execute_steps,
        }, str(self.device), train=True)
        self.model = model.net
        if not self.bf16:
            self.model.float()
        self.inputs = model.processor.inputs
        self.outputs = model.processor.outputs
        self.pack = pi.observation

    def _load_robotwin(self, recipe, checkpoint):
        """Load the RoboTwin OpenPI checkpoint and action transforms."""
        if not (checkpoint / "model.safetensors").is_file():
            raise ValueError("RoboTwin needs the PyTorch model.safetensors in its OpenPI checkpoint directory")
        from openpi.policies.policy_config import create_trained_policy
        from openpi.training.checkpoints import load_norm_stats
        from openpi.training.config import get_config

        cfg = get_config(recipe["openpi_config"])
        if (cfg.model.action_horizon, cfg.model.action_dim) != (self.horizon, self.action_dim):
            raise ValueError("RoboTwin checkpoint and recipe action shape differ")
        asset = recipe.get("assets_id")
        if asset is None:
            assets = sorted(p.name for p in (checkpoint / "assets").iterdir() if p.is_dir())
            if len(assets) != 1:
                raise ValueError("Set policy.assets_id for the selected RoboTwin normalization")
            asset = assets[0]
        norm_stats = load_norm_stats(checkpoint / "assets", asset)
        policy = create_trained_policy(cfg, checkpoint, norm_stats=norm_stats, pytorch_device=str(self.device))
        self.model = policy._model
        self.inputs, self.outputs = policy._input_transform, policy._output_transform
        self.model.gradient_checkpointing_enable()
        self.pack = self._pack_robotwin

    def _load_lerobot(self, recipe, checkpoint):
        """Load the RoboCasa LeRobot checkpoint and its processors."""
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors.torch import load_file

        base = require_path(recipe.get("base", str(checkpoint)), "policy.base")
        cfg = PI05Config.from_pretrained(str(base))
        if (cfg.chunk_size, cfg.max_action_dim) != (self.horizon, self.action_dim):
            raise ValueError("RoboCasa checkpoint and recipe action shape differ")
        cfg.device = str(self.device)
        cfg.gradient_checkpointing, cfg.compile_model = True, False
        cfg.freeze_vision_encoder = cfg.train_expert_only = False
        policy = PI05Policy(cfg)
        weights = load_file(str(checkpoint / "model.safetensors"), device="cpu")
        if checkpoint == base:
            weights = policy._convert_openpi_state_dict(weights)
        policy.load_state_dict(weights, strict=True)
        self.model = policy.to(self.device)
        self.model.model.gradient_checkpointing_enable()
        self.inputs, self.outputs = make_pre_post_processors(
            cfg, pretrained_path=str(base), preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(require_path(recipe["tokenizer"], "policy.tokenizer"))},
                "device_processor": {"device": str(self.device)},
            },
        )
        self.pack = self._pack_robocasa

    @staticmethod
    def _pack_robotwin(obs, language):
        """Format RoboTwin views and state for the OpenPI processor."""
        return {
            "state": obs["state"],
            "images": {name: obs[f"{cam}_camera"].transpose(2, 0, 1) for name, cam in zip(
                ("cam_high", "cam_left_wrist", "cam_right_wrist"), ("head", "left", "right"), strict=True
            )},
            "prompt": language,
        }

    @staticmethod
    def _pack_robocasa(obs, language):
        """Format RoboCasa views and state for the LeRobot processor."""
        state = np.concatenate([obs["proprio_base_rel"], obs["proprio_ext"], obs["proprio"][:2]])
        batch = {"task": language, "observation.state": torch.as_tensor(state, dtype=torch.float32)}
        for name, key in zip(("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
                             ("primary_image", "secondary_image", "wrist_image"), strict=True):
            resized = Image.fromarray(obs[key]).resize((128, 128), Image.Resampling.BILINEAR)
            batch[f"observation.images.{name}_image"] = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
        return batch

    def prepare(self, observations, languages, actions=None):
        """Make a model batch from observations and optional action targets."""
        rows = []
        for index, (obs, lang) in enumerate(zip(observations, languages, strict=True)):
            packed = self.pack(obs, lang)
            if actions is not None:
                action = actions[index]
                if self.implementation == "lerobot":
                    packed["action"] = torch.as_tensor(action)[None]
                else:
                    packed["actions"] = action
            value = self.inputs(packed)
            if self.implementation == "lerobot":
                normalized = {}
                for key, tensor in value.items():
                    if not isinstance(tensor, torch.Tensor):
                        continue
                    ndim = 3 if key.startswith("observation.images.") else 2 if key == "action" else 1
                    normalized[key] = tensor[0] if tensor.ndim == ndim + 1 else tensor
                value = normalized
            rows.append(value)
        return to_device(default_collate(rows), self.device, floating_dtype=torch.float32)

    def _lerobot_inputs(self, context):
        """Build the LeRobot image, language, and memory inputs."""
        images, masks = self.model._preprocess_images(context)
        memory, memory_mask = self.model._prepare_memory_states(context)
        return images, masks, context["observation.language.tokens"], context["observation.language.attention_mask"], memory, memory_mask

    def prepare_flow(self, context):
        """Cache prefix attention for action denoising."""
        if self.implementation == "lerobot":
            from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

            model = self.model.model
            prefix, pad, attention = model.embed_prefix(*self._lerobot_inputs(context))
            language_model = model.paligemma_with_expert.paligemma.model.language_model
            mask_options = {"dtype": prefix.dtype if model.use_typed_attention_masks else None}
            flow_args = ()
        else:
            from openpi.models.model import Observation
            from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

            model = self.model
            images, masks, tokens, language_mask, state = model._preprocess_observation(
                Observation.from_dict(context), train=False,
            )
            prefix, pad, attention = model.embed_prefix(images, masks, tokens, language_mask)
            language_model = model.paligemma_with_expert.paligemma.language_model
            mask_options = {}
            flow_args = (state,)
        prefix_attention = model._prepare_attention_masks_4d(make_att_2d_masks(pad, attention), **mask_options)
        language_model.config._attn_implementation = "eager"
        _, cache = model.paligemma_with_expert(
            attention_mask=prefix_attention, position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None, inputs_embeds=[prefix, None], use_cache=True,
        )
        return (*flow_args, pad, cache)

    def velocity(self, context, state, time):
        """Evaluate action velocity with the selected model implementation."""
        model = self.model.model if self.implementation == "lerobot" else self.model
        return model.denoise_step(*context, state, time).float()

    def encode_reference(self, context):
        """Return the action targets in the model's coordinate space."""
        if self.implementation == "lerobot":
            return self.model.prepare_action(context)
        return context["actions"]

    def decode(self, context, actions):
        """Convert the model's outputs to native action chunks."""
        if self.implementation == "lerobot":
            return [self.outputs(chunk[..., :self.native_dim]).detach().float().cpu().numpy() for chunk in actions]
        states = context["state"].float().cpu().numpy()
        arrays = actions.detach().float().cpu().numpy()
        return [self.outputs({"state": state, "actions": chunk})["actions"]
                for state, chunk in zip(states, arrays, strict=True)]

    def flow_matching_errors(self, context):
        """Compute the model's per-action flow-matching errors."""
        actions = self.encode_reference(context)
        if self.implementation == "lerobot":
            images, masks, tokens, language_mask, memory, memory_mask = self._lerobot_inputs(context)
            model = self.model.model
            noise = model.sample_noise(actions.shape, actions.device)
            time = model.sample_time(actions.shape[0], actions.device)
            losses = model(images, masks, tokens, language_mask, actions, noise, time,
                           states=memory, state_masks=memory_mask)
            return losses[..., :self.native_dim]
        from openpi.models.model import Observation

        return self.model(Observation.from_dict(context), actions)


def load_policy(config, device, checkpoint=None):
    """Load a policy and apply an optional round checkpoint."""
    name = config["policy"]["name"]
    policy = {"fastwam": FastWAM, "pi05": Pi05}[name](config, device)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["policy"]
        result = policy.load_state_dict(state, strict=False)
        unexpected = [key for key in result.missing_keys if not key.startswith("model.text_encoder.")]
        if result.unexpected_keys or unexpected:
            raise ValueError(f"Checkpoint does not match {name}: {result}")
    return policy.eval()
