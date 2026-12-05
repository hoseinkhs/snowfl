from __future__ import annotations

import copy
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.model_utils import prune, Classifier, Scaler


def _get_norm_layer(norm_type: str, num_features: int, num_groups: int = 8, track_running_stats: bool = False) -> nn.Module:
    norm_type = str(norm_type).lower()
    if norm_type in ('gn', 'groupnorm', 'group'):
        groups = min(num_groups, num_features)
        while num_features % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_features)
    elif norm_type in ('ln', 'layernorm', 'layer'):
        return nn.GroupNorm(1, num_features)
    else:
        return nn.BatchNorm2d(num_features, track_running_stats=track_running_stats)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_type: str = 'bn',
        num_groups: int = 8,
        scale: float = 1.0,
        track_running_stats: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = _get_norm_layer(norm_type, planes, num_groups, track_running_stats)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = _get_norm_layer(norm_type, planes, num_groups, track_running_stats)
        self.downsample = downsample

        if scale < 1.0:
            self.scaler = Scaler(scale)
        else:
            self.scaler = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.scaler(self.conv1(x))))
        out = self.bn2(self.scaler(self.conv2(out)))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = F.relu(out)
        return out


def _make_layer(
    block: type, in_planes: int, planes: int, blocks: int, stride: int = 1,
    norm_type: str = 'bn', num_groups: int = 8, scale: float = 1.0,
    track_running_stats: bool = False
) -> nn.Sequential:
    downsample = None
    if stride != 1 or in_planes != planes * block.expansion:
        downsample = nn.Sequential(
            nn.Conv2d(
                in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False
            ),
            _get_norm_layer(norm_type, planes * block.expansion, num_groups, track_running_stats),
        )

    layers: List[nn.Module] = [
        block(in_planes, planes, stride, downsample, norm_type, num_groups, scale, track_running_stats)
    ]
    in_planes = planes * block.expansion
    for _ in range(1, blocks):
        layers.append(block(in_planes, planes, 1, None, norm_type, num_groups, scale, track_running_stats))
    return nn.Sequential(*layers)


class ResNetEarlyExit(nn.Module):
    def __init__(
        self,
        block: type,
        layers: Sequence[int],
        num_classes: int = 10,
        *,
        depth: Optional[int] = None,
        no_of_exits: Optional[int] = None,
        blks_to_exit: Optional[Sequence[int]] = None,
        allow_dup_exits: bool = False,
        width_scale: float = 1.0,
        last_exit_only: bool = False,
        freeze_base: bool = False,
        cifar: bool = True,
        norm_type: str = 'bn',
        num_groups: int = 8,
        track_running_stats: bool = False,
    ) -> None:
        super().__init__()

        self.cifar = cifar
        self.width_scale = float(width_scale)
        self._return_last_only = bool(last_exit_only)
        self.last_exit_only = self._return_last_only
        self.norm_type = norm_type
        self.num_groups = num_groups
        self.track_running_stats = track_running_stats

        base_planes_init = 16 if cifar else 64
        self.in_planes = int(base_planes_init * self.width_scale)

        if self.width_scale < 1.0:
            self.scaler = Scaler(self.width_scale)
        else:
            self.scaler = nn.Identity()

        if cifar:
            self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.bn1 = _get_norm_layer(norm_type, self.in_planes, num_groups, track_running_stats)
        self.relu = nn.ReLU(inplace=True)

        stage_planes = [16, 32, 64] if cifar else [64, 128, 256, 512]
        self.layers: nn.ModuleList = nn.ModuleList()

        max_blocks = int(depth) if depth is not None else int(sum(layers))
        blocks_built = 0
        for s, n_blocks in enumerate(layers):
            if blocks_built >= max_blocks:
                break
            take = min(n_blocks, max_blocks - blocks_built)
            planes = int(stage_planes[s] * self.width_scale)
            stride = 1 if s == 0 else 2
            self.layers.append(_make_layer(
                block, self.in_planes, planes, take, stride,
                norm_type, num_groups, self.width_scale, track_running_stats
            ))
            self.in_planes = planes * block.expansion
            blocks_built += take

        block_dims: List[int] = []
        for stage in self.layers:
            for blk in stage:
                if hasattr(blk, "bn2"):
                    if hasattr(blk.bn2, 'num_features'):
                        block_dims.append(int(blk.bn2.num_features))
                    elif hasattr(blk.bn2, 'num_channels'):
                        block_dims.append(int(blk.bn2.num_channels))
                    else:
                        block_dims.append(int(self.in_planes))
                else:
                    block_dims.append(int(self.in_planes))

        self.total_blocks = len(block_dims)

        def _norm_exits(cands: Sequence[int], total: int) -> List[int]:
            out = []
            for b in cands:
                b = int(b)
                if b < 0:
                    b = total + b
                b = max(0, min(b, total - 1))
                out.append(b)
            return out

        if blks_to_exit is not None:
            self.blks_to_exit = _norm_exits(list(blks_to_exit), self.total_blocks)
        else:
            if no_of_exits and self.total_blocks > 0:
                step = max(1, self.total_blocks // int(no_of_exits))
                self.blks_to_exit = list(range(step - 1, self.total_blocks, step))[: int(no_of_exits)]
            else:
                self.blks_to_exit = [self.total_blocks - 1] if self.total_blocks > 0 else []

        if self.total_blocks > 0:
            if not self.blks_to_exit:
                self.blks_to_exit = [self.total_blocks - 1]
            else:
                self.blks_to_exit[-1] = self.total_blocks - 1

        if not allow_dup_exits and len(set(self.blks_to_exit)) != len(self.blks_to_exit):
            seen = set()
            uniq: List[int] = []
            for b in self.blks_to_exit:
                if b not in seen:
                    seen.add(b)
                    uniq.append(b)
            self.blks_to_exit = uniq

        self.exit_heads = nn.ModuleList()
        if self.total_blocks > 0 and self.blks_to_exit:
            self.exit_heads = nn.ModuleList([
                Classifier(
                    in_planes=block_dims[b],
                    num_classes=num_classes,
                    reduction=block.expansion,
                    scale=self.width_scale,
                    track_running_stats=track_running_stats,
                )
                for b in self.blks_to_exit
            ])

        if freeze_base:
            for name, p in self.named_parameters():
                if not name.startswith("exit_heads"):
                    p.requires_grad = False

        self.all_state_dict_keys = list(self.state_dict().keys())
        self.trainable_state_dict_keys = [n for n, p in self.named_parameters() if p.requires_grad]
        self.active_exit: Optional[int] = None

    def forward(self, x: torch.Tensor):
        if (not hasattr(self, "_heads_at_block")) or (getattr(self, "_heads_sig", None) != tuple(self.blks_to_exit)):
            heads_at = {}
            for i, b in enumerate(self.blks_to_exit):
                heads_at.setdefault(int(b), []).append(i)
            self._heads_at_block = heads_at
            self._heads_sig = tuple(self.blks_to_exit)

        outs = [None] * len(self.blks_to_exit)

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
                        outs[i] = self.exit_heads[i](x)
                blk_idx += 1

        valid = [o for o in outs if o is not None]

        if self.active_exit is not None:
            i = int(self.active_exit)
            return valid[i]

        last_only = getattr(self, "last_exit_only", getattr(self, "_return_last_only", False))
        if last_only:
            return valid[-1] if valid else None
        return valid


def exit_resnet_template(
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
    norm_type: str = 'bn',
    num_groups: int = 8,
    track_running_stats: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    **kwargs,
) -> ResNetEarlyExit:
    if blks_to_exit is None and ee_layer_locations is not None:
        blks_to_exit = ee_layer_locations

    name_lower = model_name.lower()

    if "18" in name_lower:
        layers = [2, 2, 2, 2]
        default_cifar = False
    elif "34" in name_lower:
        layers = [3, 4, 6, 3]
        default_cifar = False
    elif "56" in name_lower:
        layers = [9, 9, 9]
        default_cifar = True
    elif "110" in name_lower:
        layers = [18, 18, 18]
        default_cifar = True
    elif "44" in name_lower:
        layers = [7, 7, 7]
        default_cifar = True
    elif "32" in name_lower:
        layers = [5, 5, 5]
        default_cifar = True
    elif "20" in name_lower:
        layers = [3, 3, 3]
        default_cifar = True
    else:
        layers = [18, 18, 18]
        default_cifar = True

    if cifar is None:
        cifar = default_cifar

    model = ResNetEarlyExit(
        BasicBlock,
        layers,
        num_classes=num_classes,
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
    )

    if device is not None:
        model = model.to(device)

    return model
