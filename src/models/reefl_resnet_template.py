from __future__ import annotations

import os
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_func_from_config
from src.models.model_utils import trunc_normal_
from src.models.accumulator_nets import Ree
from src.models.resnet_exit_template import ResNetEarlyExit, BasicBlock


class _FiLMGen(nn.Module):
    def __init__(self, dim: int, channels: int):
        super().__init__()
        self.channels = channels
        self.to_film = nn.Linear(dim, 2 * channels)
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

    def forward(self, token: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        film = self.to_film(token)
        scale, shift = film.chunk(2, dim=1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]
        return feat * (1.0 + scale) + shift


class ReeFLResNetEarlyExit(ResNetEarlyExit):
    def __init__(
        self,
        block: type,
        layers: Sequence[int],
        num_classes: int = 10,
        *,
        accumulator_cfg: Optional[dict] = None,
        modulation: bool = False,
        depth: Optional[int] = None,
        no_of_exits: Optional[int] = None,
        blks_to_exit: Optional[Sequence[int]] = None,
        allow_dup_exits: bool = False,
        width_scale: float = 1.0,
        last_exit_only: bool = False,
        freeze_base: bool = False,
        cifar: bool = True,
        norm_type: str = "bn",
        num_groups: int = 8,
        track_running_stats: bool = False,
        accumulator_dim: int = 256,
        accumulator_max_tokens: int = 4,
        base_model: str = "resnet",
    ) -> None:
        super().__init__(
            block,
            layers,
            num_classes=num_classes,
            depth=depth,
            no_of_exits=no_of_exits,
            blks_to_exit=blks_to_exit,
            allow_dup_exits=allow_dup_exits,
            width_scale=width_scale,
            last_exit_only=last_exit_only,
            freeze_base=False,
            cifar=cifar,
            norm_type=norm_type,
            num_groups=num_groups,
            track_running_stats=track_running_stats,
        )

        self.modulation = bool(modulation)

        block_dims: List[int] = []
        for stage in self.layers:
            for blk in stage:
                if hasattr(blk, "bn2") and hasattr(blk.bn2, "num_features"):
                    block_dims.append(int(blk.bn2.num_features))
                elif hasattr(blk, "bn2") and hasattr(blk.bn2, "num_channels"):
                    block_dims.append(int(blk.bn2.num_channels))
                else:
                    block_dims.append(int(self.in_planes))
        self._block_dims = block_dims
        self.exit_tap_channels = [block_dims[b] for b in self.blks_to_exit]
        n_exits = len(self.blks_to_exit)

        d = int(accumulator_dim)
        try:
            from omegaconf import OmegaConf, DictConfig
            if isinstance(accumulator_cfg, DictConfig):
                accumulator_cfg = OmegaConf.to_container(accumulator_cfg, resolve=True)
        except Exception:
            pass
        if accumulator_cfg is None:
            accumulator_cfg = {}
        _raw_args = accumulator_cfg.get("args", {}) or {}
        try:
            from omegaconf import OmegaConf, DictConfig
            if isinstance(_raw_args, DictConfig):
                _raw_args = OmegaConf.to_container(_raw_args, resolve=True)
        except Exception:
            pass
        acc_args = dict(_raw_args)
        acc_num_classes = int(acc_args.pop("num_classes", num_classes))
        acc_args.pop("dim", None)
        acc_args.pop("max_tokens", None)
        acc_args.setdefault("modulation", self.modulation)
        if not self.modulation:
            acc_args["modulation"] = False

        acc_args.setdefault("recurrent_steps", 1)
        acc_args.setdefault("heads", 8)
        acc_args.setdefault("depth", 1)
        acc_args.setdefault("attn_dim", 16)
        acc_args.setdefault("mlp_ratio", 1.35)
        acc_args.setdefault("exit_head", "normlinear")

        acc_max_tokens = max(int(accumulator_max_tokens), int(n_exits))
        self.accumulator = Ree(
            base_model=base_model,
            num_classes=acc_num_classes,
            dim=d,
            max_tokens=acc_max_tokens,
            **acc_args,
        )
        self.accumulator_dim = d

        self.exit_proj = nn.ModuleList(
            [nn.Linear(int(c), d) for c in self.exit_tap_channels]
        )
        for lin in self.exit_proj:
            trunc_normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

        self.film = nn.ModuleList()
        if self.modulation:
            self.film = nn.ModuleList(
                [_FiLMGen(d, int(c)) for c in self.exit_tap_channels[:-1]]
            )

        self.exit_heads = nn.ModuleList([nn.Identity() for _ in range(n_exits)])

        if freeze_base:
            trainable_prefixes = ("accumulator", "exit_proj", "film")
            for name, p in self.named_parameters():
                if not name.startswith(trainable_prefixes):
                    p.requires_grad = False

        self.all_state_dict_keys = list(self.state_dict().keys())
        self.trainable_state_dict_keys = [
            n for n, p in self.named_parameters() if p.requires_grad
        ]
        self.active_exit: Optional[int] = None

    def forward(self, x: torch.Tensor):
        if (not hasattr(self, "_heads_at_block")) or (
            getattr(self, "_heads_sig", None) != tuple(self.blks_to_exit)
        ):
            heads_at: dict = {}
            for i, b in enumerate(self.blks_to_exit):
                heads_at.setdefault(int(b), []).append(i)
            self._heads_at_block = heads_at
            self._heads_sig = tuple(self.blks_to_exit)

        n_exits = len(self.blks_to_exit)
        outs: List[Optional[torch.Tensor]] = [None] * n_exits
        tokens: List[torch.Tensor] = []

        x = F.relu(self.bn1(self.scaler(self.conv1(x))))
        if not getattr(self, "cifar", True):
            x = self.maxpool(x)

        blk_idx = 0
        for stage in self.layers:
            for blk in stage:
                x = blk(x)
                idxs = self._heads_at_block.get(blk_idx)
                if idxs:
                    for i in idxs:
                        pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
                        token_i = self.exit_proj[i](pooled)[:, None, :]
                        tokens.append(token_i)

                        seq = torch.cat(tokens, dim=1)
                        mod = self.accumulator(seq)
                        logit = self.accumulator.head(mod[:, 0] + seq[:, -1])
                        outs[i] = logit

                        if self.modulation and i < len(self.film):
                            x = self.film[i](mod[:, -1], x)
                blk_idx += 1

        valid = [o for o in outs if o is not None]

        if self.active_exit is not None:
            return valid[int(self.active_exit)]

        last_only = getattr(
            self, "last_exit_only", getattr(self, "_return_last_only", False)
        )
        if last_only:
            return valid[-1] if valid else None
        return valid


def reefl_resnet_template(
    *,
    model_name: str = "resnet110",
    depth: Optional[int] = None,
    num_classes: int = 10,
    no_of_exits: Optional[int] = None,
    blks_to_exit: Optional[Sequence[int]] = None,
    ee_layer_locations: Optional[Sequence[int]] = None,
    allow_dup_exits: bool = False,
    width_scale: float = 1.0,
    last_exit_only: bool = False,
    freeze_base: bool = False,
    cifar: Optional[bool] = None,
    norm_type: str = "bn",
    num_groups: int = 8,
    track_running_stats: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    accumulator: Optional[dict] = None,
    modulation: bool = False,
    accumulator_dim: int = 256,
    accumulator_max_tokens: int = 4,
    base_model: str = "resnet",
    **kwargs,
) -> ReeFLResNetEarlyExit:
    if blks_to_exit is None and ee_layer_locations is not None:
        blks_to_exit = ee_layer_locations

    if "freeze_base_model" in kwargs and kwargs["freeze_base_model"] is not None:
        freeze_base = bool(kwargs["freeze_base_model"])

    name_lower = model_name.lower()
    if "18" in name_lower:
        layers = [2, 2, 2, 2]; default_cifar = False
    elif "34" in name_lower:
        layers = [3, 4, 6, 3]; default_cifar = False
    elif "56" in name_lower:
        layers = [9, 9, 9]; default_cifar = True
    elif "110" in name_lower:
        layers = [18, 18, 18]; default_cifar = True
    elif "44" in name_lower:
        layers = [7, 7, 7]; default_cifar = True
    elif "32" in name_lower:
        layers = [5, 5, 5]; default_cifar = True
    elif "20" in name_lower:
        layers = [3, 3, 3]; default_cifar = True
    else:
        layers = [18, 18, 18]; default_cifar = True

    if cifar is None:
        cifar = default_cifar

    model = ReeFLResNetEarlyExit(
        BasicBlock,
        layers,
        num_classes=num_classes,
        accumulator_cfg=(dict(accumulator) if accumulator is not None else None),
        modulation=modulation,
        depth=depth,
        no_of_exits=no_of_exits,
        blks_to_exit=blks_to_exit,
        allow_dup_exits=allow_dup_exits,
        width_scale=width_scale,
        last_exit_only=last_exit_only,
        freeze_base=freeze_base,
        cifar=cifar,
        norm_type=norm_type,
        num_groups=num_groups,
        track_running_stats=track_running_stats,
        accumulator_dim=accumulator_dim,
        accumulator_max_tokens=accumulator_max_tokens,
        base_model=base_model,
    )

    if device is not None:
        model = model.to(device)

    return model
