"""Rank ownership, global batching, and one optimizer interface."""

import itertools
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
from torch import distributed as dist


@dataclass(frozen=True)
class Ranks:
    rank: int
    size: int
    device: torch.device

    @classmethod
    def connect(cls):
        """Select the local device and initialize the distributed group."""
        rank, size = (int(os.environ.get(key, default)) for key, default in (("RANK", 0), ("WORLD_SIZE", 1)))
        local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
        else:
            device = torch.device("cpu")
        if size > 1:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=40))
        return cls(rank, size, device)

    def gather(self, items):
        """Combine each rank's items in rank order."""
        if self.size == 1:
            return items
        results = [None] * self.size
        dist.all_gather_object(results, items)
        return list(itertools.chain.from_iterable(results))

    def barrier(self):
        """Synchronize the distributed ranks."""
        if self.size > 1:
            dist.barrier()


def global_batches(items, masses, global_size, seed, ranks):
    """One permutation across ranks. A padded slot participates with zero weight."""
    if not items or len(items) != len(masses) or sum(masses) <= 0:
        raise ValueError("A training epoch needs a nonempty, positively weighted dataset")
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    padded_count = ((len(order) + global_size - 1) // global_size) * global_size
    scale = padded_count / sum(masses)
    for start in range(0, len(order), global_size):
        block = order[start : start + global_size]
        examples = [(items[index], masses[index] * scale) for index in block]
        examples.extend([(items[block[0]], 0.0)] * (global_size - len(block)))
        yield examples[ranks.rank :: ranks.size]


class Step(torch.nn.Module):
    def __init__(self, policy, objective, config):
        """Bind the policy, training objective, and recipe."""
        super().__init__()
        self.policy = policy
        self.objective = objective
        self.config = config

    def forward(self, items):
        """Compute the training loss for each item in the batch."""
        return self.objective(self.policy, items, self.config)


class Learner:
    def __init__(self, policy, objective, config, ranks):
        """Configure gradient accumulation and the selected optimizer backend."""
        train = self.train = config["train"]
        self.ranks = ranks
        self.backend = train["backend"]
        self.module = Step(policy, objective, config)
        self.micro = train["micro_batch_size"]
        self.global_size = train["global_batch_size"]
        replicas = ranks.size * self.micro
        if self.global_size % replicas:
            raise ValueError(f"Global batch must be divisible by ranks × micro batch ({replicas})")
        self.accumulation = self.global_size // replicas
        self.bf16 = train["precision"] == "bf16" and ranks.device.type == "cuda"
        if self.backend != "ddp" and ranks.device.type != "cuda":
            raise RuntimeError(f"{self.backend} requires CUDA")
        self.model = self._wrap(self.module)
        self.optimizer = self._optimizer(self.model.parameters())
        if self.backend == "deepspeed":
            self.model, self.optimizer = self._deepspeed(self.model, self.optimizer)

    def _wrap(self, module):
        """Wrap the training module for its distributed backend."""
        ranks = self.ranks
        if self.backend == "fsdp":
            from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel, MixedPrecision

            if not dist.is_initialized():
                raise RuntimeError("Launch FSDP with torchrun and at least two CUDA ranks")
            param = torch.bfloat16 if self.bf16 else None
            frozen = [parameter for parameter in module.parameters() if not parameter.requires_grad]
            return FullyShardedDataParallel(
                module, device_id=ranks.device, use_orig_params=True,
                mixed_precision=MixedPrecision(param_dtype=param, reduce_dtype=torch.float32),
                cpu_offload=CPUOffload(offload_params=self.train["cpu_offload"]),
                limit_all_gathers=True,
                ignored_states=frozen or None,
            )
        module.to(ranks.device)
        if self.backend == "ddp" and ranks.size > 1:
            return torch.nn.parallel.DistributedDataParallel(
                module,
                device_ids=[ranks.device.index] if ranks.device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        return module

    def _optimizer(self, parameters):
        """Create AdamW for the trainable parameters."""
        optimizer = torch.optim.AdamW
        if self.backend == "deepspeed" and self.train["cpu_offload"]:
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            optimizer = DeepSpeedCPUAdam
        parameters = [parameter for parameter in parameters if parameter.requires_grad]
        return optimizer(
            parameters, lr=self.train["learning_rate"], betas=tuple(self.train["betas"]),
            weight_decay=self.train["weight_decay"],
        )

    def _deepspeed(self, model, optimizer):
        """Initialize the DeepSpeed engine with ZeRO-2."""
        import deepspeed

        # The contiguous ZeRO-2 buffer must fit the largest individual gradient.
        largest = max(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        zero = {
            "stage": 2, "overlap_comm": False, "contiguous_gradients": True,
            "reduce_bucket_size": max(25_000_000, largest), "allgather_bucket_size": 25_000_000,
        }
        if self.train["cpu_offload"]:
            zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
        engine, optimizer, _, _ = deepspeed.initialize(
            model=model, optimizer=optimizer, dist_init_required=not dist.is_initialized(),
            config={
                "train_batch_size": self.global_size,
                "train_micro_batch_size_per_gpu": self.micro,
                "gradient_accumulation_steps": self.accumulation,
                "torch_autocast": {"enabled": self.bf16, "dtype": "bfloat16"},
                "zero_optimization": zero,
                "zero_allow_untested_optimizer": True,
                "gradient_clipping": self.train["max_grad_norm"],
                "steps_per_print": 10_000,
            },
        )
        return engine, optimizer

    def update(self, slots, load_item):
        """Each rank completes the same amount of work, including the last partial batch."""
        total = torch.zeros((), device=self.ranks.device)
        autocast = self.bf16 and self.backend != "deepspeed"
        for start in range(0, len(slots), self.micro):
            batch = slots[start : start + self.micro]
            sync = start + self.micro == len(slots)
            sync_context = nullcontext()
            if not sync and self.backend != "deepspeed" and hasattr(self.model, "no_sync"):
                sync_context = self.model.no_sync()
            items = [load_item(item) for item, _ in batch]
            with sync_context:
                with torch.autocast(device_type=self.ranks.device.type, dtype=torch.bfloat16, enabled=autocast):
                    losses = self.model(items).float()
                weights = losses.new_tensor([weight for _, weight in batch])
                loss = (losses * weights).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is nonfinite")
                total += loss.detach() / self.accumulation
                if self.backend == "deepspeed":
                    self.model.backward(loss)
                    self.model.step()
                else:
                    (loss / self.accumulation).backward()
        if self.backend != "deepspeed":
            if self.backend == "fsdp":
                self.model.clip_grad_norm_(self.train["max_grad_norm"])
            else:
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.train["max_grad_norm"])
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if self.ranks.size > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return float(total / self.ranks.size)

    def save(self, directory):
        """Write one portable policy checkpoint for the next rollout."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.backend == "fsdp":
            from torch.distributed.fsdp import (
                FullStateDictConfig, FullyShardedDataParallel, StateDictType,
            )

            with FullyShardedDataParallel.state_dict_type(
                self.model, StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                state = self.model.state_dict()
        else:
            state = self.module.state_dict() if self.ranks.rank == 0 else {}
        path = directory / "checkpoint.pt"
        if self.ranks.rank == 0:
            policy = {key.removeprefix("policy."): value for key, value in state.items()}
            tmp = path.with_suffix(".partial")
            torch.save({"policy": policy}, tmp)
            tmp.replace(path)
        self.ranks.barrier()
        return path
