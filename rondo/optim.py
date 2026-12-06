"""Production optimizer and learning-rate schedule helpers for Rondo."""

from collections import defaultdict
import math

import torch
from torch import nn
from torch.optim import Optimizer


_ADAMW_MODULE_NAMES = {
    "embedding", "embeddings", "token_embedding", "position_embedding",
    "memory", "head", "lm_head", "output_head",
}


def parameter_groups(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Split unique trainable parameters into Muon hidden matrices and AdamW."""
    adamw_ids = set()
    for name, module in model.named_modules(remove_duplicate=False):
        parts = name.split(".") if name else ()
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag)) or any(
            part in _ADAMW_MODULE_NAMES for part in parts
        ):
            adamw_ids.update(id(parameter) for parameter in module.parameters())

    unique = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if parameter.requires_grad:
            record = unique.setdefault(id(parameter), [parameter, []])
            record[1].append(name)

    groups = {"muon": [], "adamw": []}
    for parameter, names in unique.values():
        special_name = any(
            part in _ADAMW_MODULE_NAMES
            for name in names
            for part in name.split(".")
        )
        is_hidden_matrix = parameter.ndim == 2 and id(parameter) not in adamw_ids and not special_name
        group = "muon" if is_hidden_matrix else "adamw"
        groups[group].append(parameter)
    return groups


class HybridOptimizer(Optimizer):
    """Present Muon and AdamW as one checkpointable PyTorch optimizer."""

    def __init__(self, optimizers: list[Optimizer]):
        self.optimizers = tuple(optimizers)
        parameters = [
            parameter
            for optimizer in self.optimizers
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        if not parameters or len({id(parameter) for parameter in parameters}) != len(parameters):
            raise ValueError("hybrid optimizer requires unique parameters")
        super().__init__(parameters, defaults={})
        self.param_groups = [
            group for optimizer in self.optimizers for group in optimizer.param_groups
        ]
        self._sync_state()

    def _sync_state(self):
        self.state.clear()
        for optimizer in self.optimizers:
            self.state.update(optimizer.state)

    def zero_grad(self, set_to_none: bool = True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            optimizer.step()
        self._sync_state()
        return loss

    def state_dict(self):
        state = {}
        groups = []
        next_id = 0
        for optimizer in self.optimizers:
            inner = optimizer.state_dict()
            for group in inner["param_groups"]:
                local_ids = group["params"]
                global_ids = list(range(next_id, next_id + len(local_ids)))
                state.update(
                    (global_id, inner["state"][local_id])
                    for local_id, global_id in zip(local_ids, global_ids)
                    if local_id in inner["state"]
                )
                groups.append({**group, "params": global_ids})
                next_id += len(local_ids)
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict) or set(state_dict) != {"state", "param_groups"}:
            raise ValueError("invalid hybrid optimizer state")
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]
        if not isinstance(saved_groups, list) or not isinstance(saved_state, dict):
            raise ValueError("invalid hybrid optimizer state")
        if any(
            not isinstance(group, dict) or not isinstance(group.get("params"), list)
            for group in saved_groups
        ):
            raise ValueError("invalid hybrid optimizer parameter groups")
        saved_ids = [
            parameter_id
            for group in saved_groups
            for parameter_id in group["params"]
        ]
        if (any(type(parameter_id) is not int for parameter_id in saved_ids)
                or len(set(saved_ids)) != len(saved_ids)
                or any(parameter_id not in saved_ids for parameter_id in saved_state)):
            raise ValueError("invalid hybrid optimizer parameter identifiers")

        cursor = 0
        for optimizer in self.optimizers:
            current_groups = optimizer.state_dict()["param_groups"]
            inner_groups = []
            inner_state = {}
            for current_group in current_groups:
                if cursor >= len(saved_groups):
                    raise ValueError("hybrid optimizer groups do not match")
                saved_group = saved_groups[cursor]
                current_ids = current_group["params"]
                saved_group_ids = saved_group["params"]
                if len(current_ids) != len(saved_group_ids):
                    raise ValueError("hybrid optimizer parameters do not match")
                restored_group = {**saved_group, "params": current_ids}
                if isinstance(optimizer, torch.optim.AdamW):
                    restored_group["fused"] = optimizer.param_groups[len(inner_groups)]["fused"]
                inner_groups.append(restored_group)
                inner_state.update(
                    (current_id, saved_state[saved_id])
                    for current_id, saved_id in zip(current_ids, saved_group_ids)
                    if saved_id in saved_state
                )
                cursor += 1
            optimizer.load_state_dict({"state": inner_state, "param_groups": inner_groups})
        if cursor != len(saved_groups):
            raise ValueError("hybrid optimizer groups do not match")
        self.param_groups = [
            group for optimizer in self.optimizers for group in optimizer.param_groups
        ]
        self._sync_state()


def build_optimizer(
    model: nn.Module,
    *,
    muon_lr: float,
    adamw_lr: float,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.01,
) -> HybridOptimizer:
    """Build Muon/AdamW with one step, scheduler, and checkpoint interface."""
    groups = parameter_groups(model)
    optimizers = []
    if groups["muon"]:
        muon = getattr(torch.optim, "Muon", None)
        if muon is None:
            raise RuntimeError(
                "Muon requires torch.optim.Muon (available in PyTorch 2.9+); "
                f"installed torch is {torch.__version__}. No AdamW fallback is used."
            )
        optimizers.append(
            muon(groups["muon"], lr=muon_lr, weight_decay=muon_weight_decay)
        )
    if groups["adamw"]:
        optimizers.append(
            torch.optim.AdamW(
                groups["adamw"], lr=adamw_lr, weight_decay=adamw_weight_decay,
                fused=all(parameter.is_cuda for parameter in groups["adamw"]),
            )
        )
    if not optimizers:
        raise ValueError("model has no trainable parameters")
    return HybridOptimizer(optimizers)


class WSDScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Warmup, stable, then cosine decay to a fraction of each base LR."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        decay_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ):
        if (type(total_steps) is not int or total_steps < 1
                or type(warmup_steps) is not int or warmup_steps < 0
                or type(decay_steps) is not int or decay_steps < 1
                or warmup_steps + decay_steps > total_steps):
            raise ValueError("invalid WSD step counts")
        if not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be between 0 and 1")
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(0, self.last_epoch)
        if self.warmup_steps and step < self.warmup_steps:
            ratio = (step + 1) / self.warmup_steps
        elif step < self.total_steps - self.decay_steps:
            ratio = 1.0
        else:
            progress = min(
                1.0,
                (step - (self.total_steps - self.decay_steps) + 1) / self.decay_steps,
            )
            ratio = self.min_lr_ratio + (1 - self.min_lr_ratio) * (
                1 + math.cos(math.pi * progress)
            ) / 2
        return [base_lr * ratio for base_lr in self.base_lrs]


def build_wsd_scheduler(
    optimizer: Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
) -> WSDScheduler:
    """Create a checkpointable warmup-stable-decay schedule."""
    return WSDScheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        min_lr_ratio=min_lr_ratio,
    )
