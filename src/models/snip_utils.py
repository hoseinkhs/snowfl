from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Sequence, Tuple, Union, Optional

import torch
import torch.nn as nn
from ptflops import get_model_complexity_info
import numpy as np
IdxLike = Union[torch.Tensor, Sequence[int], List[int]]


import torch
import torch.nn as nn
from typing import Union

@torch.no_grad()
def recalibrate_bn(
    model: nn.Module,
    onebatch_or_loader,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 200,
    max_per_batch: int = 256,
    reset_running_stats: bool = False,
    log_prefix: str = "",
) -> nn.Module:
    was_training = model.training
    model.to(device)
    model.train()

    touched = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.modules.batchnorm._BatchNorm):
            continue
        if name.startswith("exit_heads."):
            continue

        orig_momentum = getattr(m, "momentum", None)
        orig_track = getattr(m, "track_running_stats", False)

        nf = int(m.num_features)
        m.track_running_stats = True

        if getattr(m, "running_mean", None) is None:
            if hasattr(m, "running_mean"): delattr(m, "running_mean")
            m.register_buffer("running_mean", torch.zeros(nf, device=device))
        else:
            m.running_mean = m.running_mean.to(device)

        if getattr(m, "running_var", None) is None:
            if hasattr(m, "running_var"): delattr(m, "running_var")
            m.register_buffer("running_var", torch.ones(nf, device=device))
        else:
            m.running_var = m.running_var.to(device)

        if hasattr(m, "num_batches_tracked"):
            if getattr(m, "num_batches_tracked", None) is None:
                if hasattr(m, "num_batches_tracked"): delattr(m, "num_batches_tracked")
                m.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long, device=device))
            else:
                m.num_batches_tracked = m.num_batches_tracked.to(device, dtype=torch.long)

        if reset_running_stats:
            m.running_mean.zero_()
            m.running_var.fill_(1.0)
            if hasattr(m, "num_batches_tracked") and m.num_batches_tracked is not None:
                m.num_batches_tracked.zero_()

        m.momentum = None
        touched.append((m, orig_momentum, orig_track))

    def _is_dataloader(obj):
        try:
            from torch.utils.data import DataLoader as _DL
            return isinstance(obj, _DL)
        except Exception:
            return False

    used_batches = 0
    used_samples = 0
    if isinstance(onebatch_or_loader, tuple):
        while used_batches < int(num_batches):
            x, _ = onebatch_or_loader
            if x.size(0) == 0:
                break
            if max_per_batch and x.size(0) > max_per_batch:
                x = x[:max_per_batch]
            x = x.to(device, non_blocking=True)
            _ = model(x)
            used_batches += 1
            used_samples += int(x.size(0))
    else:
        while used_batches < int(num_batches):
            it = iter(onebatch_or_loader)
            exhausted_pass = True
            for x, _ in it:
                if used_batches >= int(num_batches):
                    break
                if x.size(0) == 0:
                    continue
                if max_per_batch and x.size(0) > max_per_batch:
                    x = x[:max_per_batch]
                x = x.to(device, non_blocking=True)
                _ = model(x)
                used_batches += 1
                used_samples += int(x.size(0))
                exhausted_pass = False
            if exhausted_pass:
                break

    for m, orig, orig_track in touched:
        m.momentum = orig
        m.track_running_stats = orig_track

    if log_prefix:
        print(f"{log_prefix}BN-updated(trunk-only): batches={used_batches}, samples={used_samples}, reset={reset_running_stats}")

    model.train() if was_training else model.eval()
    return model


from typing import Iterable


def build_scale_targets_for_resnet(
    model: nn.Module,
    scale_cfg: Union[float, Dict[str, float]],
) -> Dict[str, int]:
    if isinstance(scale_cfg, (float, int)):
        def _r_for(stage_name: Optional[str]) -> float:
            return float(scale_cfg)
    else:
        scale_dict = {str(k).lower(): float(v) for k, v in dict(scale_cfg).items()}
        def _r_for(stage_name: Optional[str]) -> float:
            if stage_name is None:
                return float(scale_dict.get("stem", 1.0))
            return float(scale_dict.get(stage_name.lower(), 1.0))

    targets: Dict[str, int] = {}

    if hasattr(model, "conv1") and isinstance(model.conv1, nn.Conv2d):
        stem_out = int(model.conv1.out_channels)
        r_stem   = _r_for(None)
        k_stem   = max(1, min(stem_out, int(r_stem * stem_out)))
        targets["conv1"] = k_stem

    if not hasattr(model, "layers"):
        return targets

    for s_idx, stage in enumerate(getattr(model, "layers")):
        stage_name = f"stage{s_idx}"
        if len(stage) == 0:
            continue
        first_block = stage[0]
        stage_out_orig = int(first_block.conv2.out_channels)

        r_stage = _r_for(stage_name)
        stage_width = max(1, min(stage_out_orig, int(r_stage * stage_out_orig)))

        for b_idx, block in enumerate(stage):
            conv1_name = f"layers.{s_idx}.{b_idx}.conv1"
            conv2_name = f"layers.{s_idx}.{b_idx}.conv2"
            targets[conv1_name] = stage_width
            targets[conv2_name] = stage_width

            if getattr(block, "downsample", None) is not None and isinstance(block.downsample, nn.Sequential):
                if len(block.downsample) >= 1 and isinstance(block.downsample[0], nn.Conv2d):
                    down_name = f"layers.{s_idx}.{b_idx}.downsample.0"
                    targets[down_name] = stage_width

    return targets


def masks_from_snip_and_targets(
    scores: Dict[str, torch.Tensor],
    targets: Dict[str, int],
    model: nn.Module,
) -> Dict[str, List[int]]:
    def _topk_or_range(sc: Optional[torch.Tensor], k: int, outc: int) -> List[int]:
        k = max(1, min(k, outc))
        import os as _os
        if _os.environ.get("SNOWFL_SNIP_FORCE_PREFIX", "0") == "1":
            return list(range(k))
        if _os.environ.get("SNOWFL_SNIP_RANDOM_SELECT", "0") == "1":
            _g = torch.Generator()
            _g.manual_seed(1234 + (int(outc) * 1000003))
            _perm = torch.randperm(int(outc), generator=_g)[:k].tolist()
            return sorted(int(i) for i in _perm)
        if sc is None or sc.numel() == 0:
            return list(range(k))
        sc = sc.float().detach().cpu().view(-1)
        k = min(k, sc.numel())
        _idx_t = torch.topk(sc, k=k, largest=True, sorted=True).indices
        if _os.environ.get("SNOWFL_SNIP_DIAG", "0") == "1" and sc.numel() > k:
            try:
                _m = torch.zeros(sc.numel(), dtype=torch.bool); _m[_idx_t] = True
                _km = float(sc[_m].mean()); _dm = float(sc[~_m].mean()); _sd = float(sc.std()) + 1e-9
                _sep = (_km - _dm) / _sd
                import logging as _lg2
                _lg2.getLogger("src.models.snip_utils").info(
                    "[SNIP-DIAG] k=%d/%d kept_sal=%.4g drop_sal=%.4g sep=%.2fsig %s"
                    % (k, sc.numel(), _km, _dm, _sep,
                       "FLAT(~=scale,no signal)" if abs(_sep) < 0.3 else "PEAKED(real selection)"))
            except Exception:
                pass
        idx = _idx_t.tolist()
        return [int(i) for i in idx]

    masks: Dict[str, List[int]] = {}

    if "conv1" in targets and hasattr(model, "conv1") and isinstance(model.conv1, nn.Conv2d):
        outc = int(model.conv1.out_channels)
        k    = int(targets["conv1"])
        sc   = scores.get("conv1", None)
        masks["conv1"] = _topk_or_range(sc, k, outc)
        try:
            import logging as _lg
            _c1 = list(masks["conv1"]); _pref = (_c1 == list(range(len(_c1))))
            _miss = (sc is None or (hasattr(sc, "numel") and sc.numel() == 0))
            _lg.getLogger("src.models.snip_utils").info(
                "[SNIP-CHECK] conv1 k=%d keep=%s score=%s is_prefix=%s -> %s"
                % (len(_c1), _c1[:12], "MISSING(fallback=prefix==scale!)" if _miss else "present",
                   _pref, "BROKEN: SNIP==scale prefix!" if (_miss or _pref) else "OK: real saliency"))
        except Exception:
            pass

    stem_out_ch = int(model.conv1.out_channels) if hasattr(model, "conv1") and isinstance(model.conv1, nn.Conv2d) else 0
    stage_width_idx = sorted(masks.get("conv1", list(range(stem_out_ch))))

    if hasattr(model, "layers"):
        for s_idx, stage in enumerate(getattr(model, "layers")):
            for b_idx, block in enumerate(stage):
                c1_name = f"layers.{s_idx}.{b_idx}.conv1"
                c2_name = f"layers.{s_idx}.{b_idx}.conv2"
                ds_name = f"layers.{s_idx}.{b_idx}.downsample.0" if getattr(block, "downsample", None) is not None else None
                is_proj = (ds_name is not None)

                if c1_name in targets:
                    outc = int(block.conv1.out_channels)
                    k    = int(targets[c1_name])
                    sc   = scores.get(c1_name, None)
                    masks[c1_name] = _topk_or_range(sc, k, outc)

                if c2_name in targets:
                    outc2 = int(block.conv2.out_channels)
                    k2    = int(targets[c2_name])

                    if is_proj:
                        sc2   = scores.get(c2_name, None)
                        keep_c2 = _topk_or_range(sc2, k2, outc2)
                        masks[c2_name] = keep_c2

                        if ds_name is not None and ds_name in targets:
                            masks[ds_name] = list(keep_c2)
                        stage_width_idx = sorted(set(int(i) for i in keep_c2))
                    else:
                        masks[c2_name] = list(stage_width_idx)

    for k in list(masks.keys()):
        uniq_sorted = sorted(set(int(i) for i in masks[k]))
        masks[k] = uniq_sorted[: max(1, len(uniq_sorted))]

    return masks
@torch.no_grad()
def make_balanced_batch_cifar(
    loader, classes: int = 10, per_class: int = 13, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    buckets = [[] for _ in range(classes)]
    need = [per_class] * classes

    for x, y in loader:
        b = x.size(0)
        for i in range(b):
            c = int(y[i])
            if need[c] > 0:
                buckets[c].append((x[i:i+1], y[i:i+1]))
                need[c] -= 1
        if all(n == 0 for n in need):
            break

    xs = torch.cat([torch.cat([xi for xi, _ in bkt], dim=0) for bkt in buckets if bkt], dim=0)
    ys = torch.cat([torch.cat([yi for _, yi in bkt], dim=0) for bkt in buckets if bkt], dim=0)
    idx = torch.randperm(xs.size(0))
    xs, ys = xs[idx], ys[idx]
    return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True)

def topk_indices_per_layer(scores: Dict[str, torch.Tensor], keep_ratio: float, min_keep: int = 1) -> Dict[str, torch.Tensor]:
    kept: Dict[str, torch.Tensor] = {}
    kr = max(0.10, min(float(keep_ratio), 1.0))
    for name, sc in scores.items():
        C = int(sc.numel())
        k = max(min_keep, min(C, int(kr * C)))
        kept[name] = torch.topk(sc, k=k, largest=True, sorted=True).indices
    return kept

def _to_idx(idx: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(idx):
        idx = torch.tensor(idx)
    return idx.detach().cpu().long()

def _sorted(idx: torch.Tensor) -> torch.Tensor:
    return _to_idx(idx).sort()[0]

def take_out_channels_conv(conv: nn.Conv2d, keep_idx: torch.Tensor) -> None:
    keep_idx = _sorted(keep_idx)
    W = conv.weight.data.index_select(0, keep_idx)
    conv.weight = nn.Parameter(W, requires_grad=conv.weight.requires_grad)
    if conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.data.index_select(0, keep_idx),
                                 requires_grad=conv.bias.requires_grad)
    conv.out_channels = int(W.size(0))

def take_in_channels_conv(conv: nn.Conv2d, keep_idx: torch.Tensor) -> None:
    keep_idx = _sorted(keep_idx)
    W = conv.weight.data.index_select(1, keep_idx)
    conv.weight = nn.Parameter(W, requires_grad=conv.weight.requires_grad)
    conv.in_channels = int(W.size(1))

def take_bn_channels(bn: Optional[nn.Module], keep_idx: torch.Tensor) -> None:
    if bn is None or not isinstance(bn, nn.BatchNorm2d):
        return
    keep_idx = _sorted(keep_idx)
    bn.weight = nn.Parameter(bn.weight.data.index_select(0, keep_idx),
                             requires_grad=bn.weight.requires_grad)
    bn.bias   = nn.Parameter(bn.bias.data.index_select(0, keep_idx),
                             requires_grad=bn.bias.requires_grad)
    bn.running_mean = bn.running_mean.index_select(0, keep_idx).clone()
    bn.running_var  = bn.running_var.index_select(0, keep_idx).clone()
    if hasattr(bn, "num_batches_tracked"):
        bn.num_batches_tracked = bn.num_batches_tracked.clone()
    bn.num_features = int(keep_idx.numel())

def apply_block_surgery(
    conv1: nn.Conv2d, bn1: Optional[nn.Module],
    conv2: nn.Conv2d, bn2: Optional[nn.Module],
    downsample_conv: Optional[nn.Conv2d],
    keep_idx1: torch.Tensor,
    keep_idx2: torch.Tensor,
    prev_keep_idx: Optional[torch.Tensor],
) -> torch.Tensor:
    keep_idx1 = _sorted(keep_idx1)
    keep_idx2 = _sorted(keep_idx2)

    if prev_keep_idx is not None:
        take_in_channels_conv(conv1, prev_keep_idx)
    take_out_channels_conv(conv1, keep_idx1)
    take_bn_channels(bn1, keep_idx1)

    take_in_channels_conv(conv2, keep_idx1)
    take_out_channels_conv(conv2, keep_idx2)
    take_bn_channels(bn2, keep_idx2)

    if downsample_conv is not None:
        if prev_keep_idx is not None:
            take_in_channels_conv(downsample_conv, prev_keep_idx)
        take_out_channels_conv(downsample_conv, keep_idx2)

    return keep_idx2

def assert_block_shapes(
    conv_in: nn.Conv2d, bn_in: Optional[nn.Module],
    conv_out: nn.Conv2d, bn_out: Optional[nn.Module],
):
    if isinstance(bn_in, nn.BatchNorm2d):
        assert bn_in.num_features == conv_in.out_channels, \
            f"bn_in {bn_in.num_features} vs conv_in.out {conv_in.out_channels}"
    if isinstance(bn_out, nn.BatchNorm2d):
        assert bn_out.num_features == conv_out.out_channels, \
            f"bn_out {bn_out.num_features} vs conv_out.out {conv_out.out_channels}"

def make_exit_head_fn(exit_id: int):
    def head_fn(model, x: torch.Tensor):
        out = model(x, exit=exit_id)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out
    return head_fn
import time

def _bn_freeze_for_grad(model: nn.Module):
    saved = []
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved.append((m, m.training, m.track_running_stats))
            m.eval()
            m.track_running_stats = True
    return saved

def _bn_restore(saved):
    for m, was_training, was_track in saved:
        if was_training:
            m.train()
        m.track_running_stats = was_track

def compute_snip_channel_scores(
    model: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    exit_index: Optional[int] = None,
    log_prefix: str = "[SNIP] ",
) -> Dict[str, torch.Tensor]:
    model.to(device)
    model.zero_grad(set_to_none=True)

    model.train(False)

    bn_saved = _bn_freeze_for_grad(model)

    if isinstance(onebatch_or_loader, tuple):
        data_iter = iter([onebatch_or_loader])
    else:
        data_iter = iter(onebatch_or_loader)

    used_batches, used_samples = 0, 0
    running_loss = 0.0
    _label_counts: Dict[int, int] = {}

    while used_batches < max(1, num_batches):
        try:
            x, y = next(data_iter)
        except StopIteration:
            break

        if x.size(0) > max_per_batch:
            x, y = x[:max_per_batch], y[:max_per_batch]

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if y.dtype != torch.long:
            y = y.long()
        try:
            for _yi in y.detach().cpu().view(-1).tolist():
                _label_counts[int(_yi)] = _label_counts.get(int(_yi), 0) + 1
        except Exception:
            pass

        with torch.enable_grad():
            out = model(x)
            _allexits = (__import__("os").environ.get("SNOWFL_SNIP_SCORE_ALLEXITS", "0") != "0")
            if isinstance(out, (list, tuple)):
                n_exits = len(out)
                if _allexits and n_exits > 1:
                    _we = [float(j + 1) for j in range(n_exits)]; _wsum = sum(_we)
                    loss = sum((_we[j] / _wsum) * loss_fn(out[j], y) for j in range(n_exits))
                    if log_prefix:
                        print(f"{log_prefix}MULTI-EXIT saliency: triangular-weighted CE over {n_exits} exits")
                else:
                    if exit_index is not None and 0 <= exit_index < n_exits:
                        out = out[exit_index]
                        if log_prefix:
                            print(f"{log_prefix}Using exit {exit_index} for SNIP loss (of {n_exits} exits)")
                    else:
                        out = out[-1]
                    loss = loss_fn(out, y)
            else:
                loss = loss_fn(out, y)
            loss.backward()

        running_loss += float(loss.detach().cpu().item())
        used_batches += 1
        used_samples += int(x.size(0))

    scores: Dict[str, torch.Tensor] = {}
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d) and layer.weight.grad is not None:
            W = layer.weight.detach()
            G = layer.weight.grad.detach()
            sc = (W * G).abs().sum(dim=(1, 2, 3))
            scores[name] = sc.cpu()
        elif isinstance(layer, nn.Linear) and layer.weight.grad is not None:
            W = layer.weight.detach()
            G = layer.weight.grad.detach()
            sc = (W * G).abs().sum(dim=1)
            scores[name] = sc.cpu()

    if log_prefix:
        exit_str = f"exit={exit_index}" if exit_index is not None else "exit=last"
        print(f"{log_prefix}SNIP: batches={used_batches}, samples={used_samples}, {exit_str}, mean_loss={running_loss/max(1,used_batches):.4f}")
        _ld = dict(sorted(_label_counts.items()))
        print(f"{log_prefix}[DATA-DIAG] scoring labels (n_classes={len(_ld)}, total={sum(_ld.values())}): {_ld}")
        try:
            _diag = []
            for _nm in ["conv1", "layers.0.0.conv1", "layers.1.0.conv1", "layers.2.0.conv1"]:
                _sc = scores.get(_nm)
                if _sc is None or _sc.numel() < 4:
                    continue
                _v = _sc.float().numpy(); _srt = np.sort(_v)[::-1]; _q = max(1, len(_srt) // 4)
                _ratio = float(_srt[:_q].mean()) / max(1e-12, float(_srt[-_q:].mean()))
                _cv = float(_v.std()) / max(1e-12, float(_v.mean()))
                _diag.append(f"{_nm}(cv={_cv:.2f},topQ/botQ={_ratio:.1f})")
            print(f"{log_prefix}[SALIENCY-DIAG] {_diag}")
        except Exception as _de:
            print(f"{log_prefix}[SALIENCY-DIAG] failed: {_de}")

    model.zero_grad(set_to_none=True)
    _bn_restore(bn_saved)
    return scores


def _map_conv_to_following_norm(model: nn.Module) -> Dict[str, str]:
    named = list(model.named_modules())
    norm_types = (nn.BatchNorm2d, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm3d)
    name_to_mod = dict(named)
    conv_names = [n for n, m in named if isinstance(m, nn.Conv2d)]
    norm_names = [n for n, m in named if isinstance(m, norm_types)]
    norm_set = set(norm_names)

    mapping: Dict[str, str] = {}

    for cn in conv_names:
        cand = None
        if cn.endswith("conv1"):
            cand = cn[:-len("conv1")] + "bn1"
        elif cn.endswith("conv2"):
            cand = cn[:-len("conv2")] + "bn2"
        elif cn.endswith("conv3"):
            cand = cn[:-len("conv3")] + "bn3"
        elif cn.endswith(".0"):
            cand = cn[:-2] + ".1"
        if cand is not None and cand in norm_set:
            cm = name_to_mod[cand]
            cv = name_to_mod[cn]
            nf = getattr(cm, "num_features", getattr(cm, "num_channels", None))
            if getattr(cm, "weight", None) is not None and nf == cv.out_channels:
                mapping[cn] = cand

    order = [n for n, _ in named]
    idx_of = {n: i for i, n in enumerate(order)}
    for cn in conv_names:
        if cn in mapping:
            continue
        cv = name_to_mod[cn]
        ci = idx_of[cn]
        for nn_name in norm_names:
            if idx_of[nn_name] <= ci:
                continue
            cm = name_to_mod[nn_name]
            nf = getattr(cm, "num_features", getattr(cm, "num_channels", None))
            if getattr(cm, "weight", None) is not None and nf == cv.out_channels:
                mapping[cn] = nn_name
                break
    return mapping


def compute_taylor_bn_channel_scores(
    model: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    exit_index: Optional[int] = None,
    log_prefix: str = "[TAYLOR-BN] ",
) -> Dict[str, torch.Tensor]:
    model.to(device)
    model.zero_grad(set_to_none=True)
    model.train(False)
    bn_saved = _bn_freeze_for_grad(model)

    conv2norm = _map_conv_to_following_norm(model)
    norm_modules = dict(model.named_modules())
    if log_prefix:
        print(f"{log_prefix}conv->following-norm mapped for {len(conv2norm)} convs "
              f"(unmapped convs fall back to |W*grad|)")

    if isinstance(onebatch_or_loader, tuple):
        data_iter = iter([onebatch_or_loader])
    else:
        data_iter = iter(onebatch_or_loader)

    acc: Dict[str, torch.Tensor] = {}
    used_batches, used_samples = 0, 0
    running_loss = 0.0

    while used_batches < max(1, num_batches):
        try:
            x, y = next(data_iter)
        except StopIteration:
            break
        if x.size(0) > max_per_batch:
            x, y = x[:max_per_batch], y[:max_per_batch]
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if y.dtype != torch.long:
            y = y.long()

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = model(x)
            _allexits = (__import__("os").environ.get("SNOWFL_SNIP_SCORE_ALLEXITS", "0") != "0")
            if isinstance(out, (list, tuple)):
                n_exits = len(out)
                if _allexits and n_exits > 1:
                    _we = [float(j + 1) for j in range(n_exits)]; _wsum = sum(_we)
                    loss = sum((_we[j] / _wsum) * loss_fn(out[j], y) for j in range(n_exits))
                else:
                    if exit_index is not None and 0 <= exit_index < n_exits:
                        out = out[exit_index]
                    else:
                        out = out[-1]
                    loss = loss_fn(out, y)
            else:
                loss = loss_fn(out, y)
            loss.backward()

        for cname, cmod in model.named_modules():
            if not isinstance(cmod, nn.Conv2d):
                continue
            nname = conv2norm.get(cname)
            sc = None
            if nname is not None:
                norm = norm_modules.get(nname)
                gw = getattr(getattr(norm, "weight", None), "grad", None)
                gb = getattr(getattr(norm, "bias", None), "grad", None)
                if gw is not None or gb is not None:
                    term = torch.zeros(cmod.out_channels, dtype=torch.float32)
                    if gw is not None and norm.weight is not None:
                        term = term + (norm.weight.detach().float() * gw.detach().float())
                    if gb is not None and norm.bias is not None:
                        term = term + (norm.bias.detach().float() * gb.detach().float())
                    sc = (term ** 2).cpu()
            if sc is None:
                gW = cmod.weight.grad
                if gW is None:
                    continue
                sc = (cmod.weight.detach() * gW.detach()).abs().sum(dim=(1, 2, 3)).float().cpu()
            if cname in acc:
                acc[cname] = acc[cname] + sc
            else:
                acc[cname] = sc

        running_loss += float(loss.detach().cpu().item())
        used_batches += 1
        used_samples += int(x.size(0))

    if log_prefix:
        print(f"{log_prefix}Taylor-FO-BN: batches={used_batches}, samples={used_samples}, "
              f"layers_scored={len(acc)}, mean_loss={running_loss/max(1,used_batches):.4f}")

    model.zero_grad(set_to_none=True)
    _bn_restore(bn_saved)
    return acc


def compute_grasp_channel_scores(
    model: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    exit_index: Optional[int] = None,
    log_prefix: str = "[GRASP] ",
) -> Dict[str, torch.Tensor]:
    model.to(device)
    model.zero_grad(set_to_none=True)
    model.train(False)
    bn_saved = _bn_freeze_for_grad(model)

    conv_params: List[Tuple[str, nn.Conv2d]] = [
        (name, layer) for name, layer in model.named_modules()
        if isinstance(layer, nn.Conv2d) and layer.weight.requires_grad
    ]
    weights = [m.weight for _, m in conv_params]

    if isinstance(onebatch_or_loader, tuple):
        data_iter = iter([onebatch_or_loader])
    else:
        data_iter = iter(onebatch_or_loader)

    acc: Dict[str, torch.Tensor] = {}
    used_batches, used_samples = 0, 0
    running_loss = 0.0

    def _exit_loss(x, y):
        out = model(x)
        _allexits = (__import__("os").environ.get("SNOWFL_SNIP_SCORE_ALLEXITS", "0") != "0")
        if isinstance(out, (list, tuple)):
            n_exits = len(out)
            if _allexits and n_exits > 1:
                _we = [float(j + 1) for j in range(n_exits)]; _wsum = sum(_we)
                return sum((_we[j] / _wsum) * loss_fn(out[j], y) for j in range(n_exits))
            if exit_index is not None and 0 <= exit_index < n_exits:
                return loss_fn(out[exit_index], y)
            return loss_fn(out[-1], y)
        return loss_fn(out, y)

    while used_batches < max(1, num_batches):
        try:
            x, y = next(data_iter)
        except StopIteration:
            break
        if x.size(0) > max_per_batch:
            x, y = x[:max_per_batch], y[:max_per_batch]
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if y.dtype != torch.long:
            y = y.long()

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = _exit_loss(x, y)
            g = torch.autograd.grad(loss, weights, create_graph=True, allow_unused=True)
            s = sum((gi * gi.detach()).sum() for gi in g if gi is not None)
            Hg = torch.autograd.grad(s, weights, retain_graph=False, allow_unused=True)

        for (cname, cmod), w, hg in zip(conv_params, weights, Hg):
            if hg is None:
                continue
            sc = (w.detach() * hg.detach()).abs().sum(dim=(1, 2, 3)).float().cpu()
            acc[cname] = acc[cname] + sc if cname in acc else sc

        running_loss += float(loss.detach().cpu().item())
        used_batches += 1
        used_samples += int(x.size(0))

    if log_prefix:
        print(f"{log_prefix}GraSP: batches={used_batches}, samples={used_samples}, "
              f"layers_scored={len(acc)}, mean_loss={running_loss/max(1,used_batches):.4f}")

    model.zero_grad(set_to_none=True)
    _bn_restore(bn_saved)
    return acc


def compute_bn_gamma_channel_scores(
    model: nn.Module,
    log_prefix: str = "[BN-GAMMA] ",
    **_ignored,
) -> Dict[str, torch.Tensor]:
    conv2norm = _map_conv_to_following_norm(model)
    norm_modules = dict(model.named_modules())
    scores: Dict[str, torch.Tensor] = {}
    for cname, cmod in model.named_modules():
        if not isinstance(cmod, nn.Conv2d):
            continue
        nname = conv2norm.get(cname)
        norm = norm_modules.get(nname) if nname is not None else None
        gamma = getattr(norm, "weight", None) if norm is not None else None
        if gamma is not None:
            scores[cname] = gamma.detach().abs().float().cpu()
        else:
            scores[cname] = cmod.weight.detach().abs().sum(dim=(1, 2, 3)).float().cpu()
    if log_prefix:
        print(f"{log_prefix}Network-Slimming: scored {len(scores)} convs by |BN.gamma| "
              f"(mapped={len(conv2norm)}, fallback=|W|)")
    return scores


def compute_magnitude_channel_scores(
    model: nn.Module,
    log_prefix: str = "[MAGNITUDE] ",
    **_ignored,
) -> Dict[str, torch.Tensor]:
    scores: Dict[str, torch.Tensor] = {}
    for cname, cmod in model.named_modules():
        if isinstance(cmod, nn.Conv2d):
            scores[cname] = cmod.weight.detach().abs().sum(dim=(1, 2, 3)).float().cpu()
    if log_prefix:
        print(f"{log_prefix}Magnitude: scored {len(scores)} convs by |W|.sum")
    return scores


def debug_dump_snip(scores: Dict[str, torch.Tensor], k: int = 5, tag: str = ""):
    total = 0
    for n, sc in scores.items():
        if sc.numel() == 0: continue
        total += int(sc.numel())
        t = torch.topk(sc, min(k, sc.numel()))
        b = torch.topk(-sc, min(k, sc.numel()))
        print(f"[SNIP{tag}] {n}: ch={sc.numel()}  top={t.indices.tolist()}  bottom={b.indices.tolist()}  "
              f"range=({float(sc.min()):.3e}, {float(sc.max()):.3e})")
    print(f"[SNIP{tag}] total_channels_scored={total}")


def compute_stage_saliency_mult(model: nn.Module, scores: Dict[str, torch.Tensor],
                                per_layer_floor: float = 0.30) -> Dict[int, float]:
    stages = list(getattr(model, "layers", []))
    nm = dict(model.named_modules())
    info = []
    for s_idx, stage in enumerate(stages):
        if len(stage) == 0:
            continue
        c1names = [f"layers.{s_idx}.{b}.conv1" for b in range(len(stage))]
        mod0 = nm.get(c1names[0])
        C = int(getattr(mod0, "out_channels", 0))
        if C <= 0:
            continue
        s_vals = [float(scores[n].float().mean()) for n in c1names
                  if scores.get(n) is not None and scores[n].numel() > 0]
        info.append((s_idx, C, len(stage), float(np.mean(s_vals)) if s_vals else 1.0))
    if not info:
        return {}
    Cs = np.array([x[1] for x in info], dtype=float)
    ns = np.array([x[2] for x in info], dtype=float)
    sal = np.array([x[3] for x in info], dtype=float)
    import os as _os
    _p = float(_os.environ.get("SNOWFL_SNIP_BUDGET_TEMP", "1.0"))
    a = sal / max(1e-9, float(sal.mean()))
    if abs(_p - 1.0) > 1e-9:
        a = np.power(np.clip(a, 1e-9, None), _p)
        a = a / max(1e-9, float(a.mean()))
    w = ns * Cs ** 2
    lam = float(np.sqrt(w.sum() / max(1e-9, float((w * a ** 2).sum()))))
    m = a * lam
    if abs(_p - 1.0) > 1e-9:
        print(f"[SNIP][GB-TEMPER] p={_p} a={[round(float(x),3) for x in a]} m={[round(float(x),3) for x in m]}")
    return {int(info[i][0]): float(m[i]) for i in range(len(info))}


def compute_global_layer_budget(
    layer_meta,
    keep_ratio: float,
    min_frac: float = 0.10,
    strict: bool = False,
    extra_floors=None,
):
    import os as _os, numpy as _np
    names = [m[0] for m in layer_meta]
    C  = _np.array([int(m[1]) for m in layer_meta], dtype=float)
    pw = _np.array([float(m[2]) for m in layer_meta], dtype=float)
    floors = _np.maximum(1.0, _np.floor(min_frac * C))
    if extra_floors:
        _xf = _np.array([float(extra_floors.get(n, 0)) for n in names], dtype=float)
        floors = _np.minimum(C, _np.maximum(floors, _xf))
    target = float((pw * _np.floor(keep_ratio * C)).sum())

    _stem_protect = float(_os.environ.get("SNOWFL_SNIP_STEM_PROTECT", "0") or "0")
    if _stem_protect > 0.0:
        _scale_ct = _np.floor(keep_ratio * C)
        _k = int(_np.ceil(min(1.0, _stem_protect) * len(C)))
        _prot = _np.arange(len(C)) < _k
        floors = _np.where(_prot, _np.maximum(floors, _scale_ct), floors).astype(float)
        print(f"[SNIP][STEM-PROTECT] floored first {int(_prot.sum())}/{len(C)} layers by depth (incl stem) "
              f"at scale count floor(keep*C) (stem_protect={_stem_protect:.2f}); "
              f"min_realized/target={float((pw*floors).sum())/max(1e-9,target):.3f}")

    _perflop = _os.environ.get("SNOWFL_SNIP_BUDGET_PERFLOP", "0") == "1"
    _norm = _os.environ.get("SNOWFL_SNIP_BUDGET_NORM", "1") == "1"
    _qd_env = _os.environ.get("SNOWFL_SNIP_SCORE_QUANT", "3")
    print(f"[SNIP][SCORE-QUANT] decimals={_qd_env} (0=off) norm={int(_norm)} "
          f"hyst={_os.environ.get('SNOWFL_SNIP_RESCORE_HYST','0')}")
    sorted_sc = []
    for (_n, _oc, _pwl, _sc) in layer_meta:
        v = _sc.float().detach().cpu().numpy() if _sc is not None and _sc.numel() else _np.zeros(int(_oc))
        if _norm:
            _mu = float(_np.abs(v).mean())
            if _mu > 1e-12:
                v = v / _mu
        if _perflop and _pwl > 0:
            v = v / float(_pwl)
        _qd = _os.environ.get("SNOWFL_SNIP_SCORE_QUANT", "3")
        if _qd not in ("0", "", "off"):
            _qmu = float(_np.abs(v).mean())
            if _qmu > 1e-12:
                v = _np.round(v / _qmu, int(_qd)) * _qmu
        sorted_sc.append(_np.sort(v)[::-1])

    crit = _os.environ.get("SNOWFL_SNIP_SALIENCY", "snip").strip().lower()
    if crit != "taylor_bn" and not _norm:
        print("[SNIP][GLOBAL-LAYER-BUDGET][WARN] saliency!=taylor_bn AND norm OFF: SNIP scores obey "
              "a conservation law (avg ∝ 1/layer-size); a global threshold will starve large "
              "layers. Set SNOWFL_SNIP_SALIENCY=taylor_bn or SNOWFL_SNIP_BUDGET_NORM=1.")
    print(f"[SNIP][NONUNIF][ACTIVE] global per-LAYER budget FIRED: saliency={crit} "
          f"unit_mean_norm={'ON' if _norm else 'OFF'} per_flop={'ON' if _perflop else 'OFF'} "
          f"keep_ratio={keep_ratio:.3f} layers={len(names)}")

    _allsc = _np.concatenate([s for s in sorted_sc if s.size > 0]) if sorted_sc else _np.zeros(1)
    _sc_cv = float(_allsc.std()) / (float(_np.abs(_allsc).mean()) + 1e-12)
    _flat_cv_thr = float(_os.environ.get("SNOWFL_SNIP_FLAT_CV", "0.30") or "0.30")
    print(f"[SNIP][GLOBAL-LAYER-BUDGET][FLAT-CV] global saliency cv={_sc_cv:.3f} "
          f"(flat_cv_thr={_flat_cv_thr:.2f})")
    if _flat_cv_thr > 0.0 and _sc_cv < _flat_cv_thr:
        ks = _np.minimum(C.astype(float),
                         _np.maximum(_np.asarray(floors, dtype=float),
                                     _np.floor(keep_ratio * C))).astype(float)
        realized = float((pw * ks).sum())
        print(f"[SNIP][GLOBAL-LAYER-BUDGET][FLAT-GUARD] saliency near-FLAT cv={_sc_cv:.3f} < "
              f"{_flat_cv_thr:.2f} -> FALLBACK to uniform floor(keep*C) budget (FLOP-fair, ==scale); "
              f"param_parity={realized/max(1e-9,target):.3f}")
        return {names[i]: int(ks[i]) for i in range(len(names))}

    def _counts_at(t):
        ks = []
        for i in range(len(names)):
            k = int((sorted_sc[i] >= t).sum())
            k = int(min(C[i], max(floors[i], k)))
            ks.append(k)
        return _np.array(ks, dtype=float)

    lo = min(float(s[-1]) for s in sorted_sc)
    hi = max(float(s[0])  for s in sorted_sc)
    ks = _counts_at(lo)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ks = _counts_at(mid)
        cur = float((pw * ks).sum())
        if abs(cur - target) <= 1e-6 * max(1.0, target):
            break
        if cur > target:
            lo = mid
        else:
            hi = mid
    realized = float((pw * ks).sum())
    _btol = float(__import__("os").environ.get("SNOWFL_SNIP_BUDGET_TOL", "0.05") or "0.05")
    if strict:
        ks = _counts_at(hi)
        if float((pw * ks).sum()) > target:
            ks = _np.asarray(floors, dtype=float).copy()
        realized = float((pw * ks).sum())
        while True:
            _best, _bi = None, -1
            for i in range(len(names)):
                _k = int(ks[i])
                if _k >= int(C[i]) or _k >= int(sorted_sc[i].size) or realized + float(pw[i]) > target:
                    continue
                _s = float(sorted_sc[i][_k])
                if _best is None or _s > _best:
                    _best, _bi = _s, i
            if _bi < 0:
                break
            ks[_bi] += 1.0
            realized += float(pw[_bi])
        print(f"[SNIP][BUDGET-TRUE] keep={keep_ratio:.3f} layers={len(names)} "
              f"cost/target={realized/max(1e-9,target):.4f}")
    elif realized > target * (1.0 + _btol):
        ks = _np.minimum(C.astype(float),
                         _np.maximum(_np.asarray(floors, dtype=float),
                                     _np.floor(keep_ratio * C))).astype(float)
        _r0 = realized; realized = float((pw * ks).sum())
        print(f"[SNIP][GLOBAL-LAYER-BUDGET][GUARD] tied/flat scores -> realized={_r0:.0f} "
              f"> target={target:.0f}*(1+{_btol:.2f}); FALLBACK to uniform per-layer budget "
              f"(FLOP-fair); new param_parity={realized/max(1e-9,target):.3f}")
    _uniform = _np.floor(keep_ratio * C).astype(int)
    _ks_i = ks.astype(int)
    _ndiff = int((_ks_i != _uniform).sum())
    print(f"[SNIP][GLOBAL-LAYER-BUDGET] keep={keep_ratio:.3f} layers={len(names)} "
          f"param_parity={realized/max(1e-9,target):.3f} "
          f"min_frac={min_frac} counts(min/med/max)="
          f"{int(ks.min())}/{int(_np.median(ks))}/{int(ks.max())}")
    print(f"[SNIP][NONUNIF] keep_counts={list(_ks_i)} (uniform would be {list(_uniform)}) "
          f"n_layers_differ={_ndiff}/{len(names)} param_parity={realized/max(1e-9,target):.3f}")
    return {names[i]: int(ks[i]) for i in range(len(names))}


def create_resnet_channel_masks(
    scores: Dict[str, torch.Tensor],
    keep_ratio: float,
    model: nn.Module,
    *,
    stage_consistent_conv1: bool = True,
    apply_flops_weighting: bool = True,
    input_size: Tuple[int, int, int] = (3, 32, 32),
    per_layer_floor: float = 0.30,
) -> Dict[str, List[int]]:
    keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
    masks: Dict[str, List[int]] = {}

    import os as _os
    if _os.environ.get("SNOWFL_SNIP_PREFIX", "") == "1":
        pmask: Dict[str, List[int]] = {}
        for _nm, _mod in model.named_modules():
            if isinstance(_mod, nn.Conv2d) and not _nm.startswith("exit_heads"):
                _oc = int(_mod.out_channels)
                pmask[_nm] = list(range(max(1, int(keep_ratio * _oc))))
        return pmask

    def _layer_score(name: str, out_ch: int) -> torch.Tensor:
        s = scores.get(name)
        if s is None or s.numel() == 0:
            return torch.ones(out_ch) / max(1, out_ch)
        return s.float().detach().cpu()

    conv_hw: Dict[str, Tuple[int, int]] = {}
    if apply_flops_weighting:
        hooks = []
        try:
            def _hook_factory(fullname: str):
                def _hook(_m, _in, out):
                    if isinstance(out, torch.Tensor):
                        if out.dim() == 4:
                            conv_hw[fullname] = (int(out.shape[-2]), int(out.shape[-1]))
                return _hook

            for n, m in model.named_modules():
                if isinstance(m, nn.Conv2d):
                    hooks.append(m.register_forward_hook(_hook_factory(n)))

            was_training = model.training
            model.eval()
            dev = next(model.parameters()).device
            x = torch.randn(1, *input_size, device=dev)
            with torch.no_grad():
                _ = model(x)
            if was_training:
                model.train()
        except Exception:
            conv_hw = {}
        finally:
            for h in hooks:
                try: h.remove()
                except Exception: pass

    def _cost_for(name: str, module: nn.Conv2d) -> float:
        if not apply_flops_weighting:
            return 1.0
        H, W = conv_hw.get(name, (0, 0))
        kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
        if H <= 0 or W <= 0:
            return float(kh * kw)
        return float(H * W * kh * kw)

    stem_name = "conv1"
    assert hasattr(model, "conv1") and isinstance(model.conv1, nn.Conv2d), "Model must have conv1"
    stem_out = int(model.conv1.out_channels)

    stages = []
    for s_idx, stage in enumerate(getattr(model, "layers")):
        blocks = []
        for b_idx, block in enumerate(stage):
            is_proj = (block.downsample is not None)
            names = dict(
                conv1=f"layers.{s_idx}.{b_idx}.conv1",
                conv2=f"layers.{s_idx}.{b_idx}.conv2",
                down=(f"layers.{s_idx}.{b_idx}.downsample.0" if is_proj else None),
            )
            blocks.append((b_idx, is_proj, names))
        stages.append(dict(s=s_idx, blocks=blocks))

    global_free: List[Tuple[str, int, torch.Tensor, float]] = []

    global_free.append((stem_name, stem_out, _layer_score(stem_name, stem_out), _cost_for(stem_name, model.conv1)))

    for s in stages:
        for b_idx, is_proj, names in s["blocks"]:
            c1_name = names["conv1"]
            mod = dict(model.named_modules()).get(c1_name, None)
            if isinstance(mod, nn.Conv2d):
                outc = int(mod.out_channels)
            else:
                outc = int(scores.get(c1_name, torch.zeros(1)).numel() or 0)
            if outc <= 0:
                continue
            global_free.append((c1_name, outc, _layer_score(c1_name, outc),
                                _cost_for(c1_name, mod) if isinstance(mod, nn.Conv2d) else 1.0))

    for s in stages:
        for b_idx, is_proj, names in s["blocks"]:
            if not is_proj:
                continue
            c2_name = names["conv2"]
            mod = dict(model.named_modules()).get(c2_name, None)
            if isinstance(mod, nn.Conv2d):
                outc = int(mod.out_channels)
            else:
                outc = int(scores.get(c2_name, torch.zeros(1)).numel() or 0)
            if outc <= 0:
                continue
            global_free.append((c2_name, outc, _layer_score(c2_name, outc),
                                _cost_for(c2_name, mod) if isinstance(mod, nn.Conv2d) else 1.0))

    import math as _math

    kept_per_layer: Dict[str, List[int]] = {}
    _global_budget = _os.environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0"
    if _global_budget:
        _nm2mod_gb = dict(model.named_modules())
        _sinfo = []
        for s in stages:
            _c1names = [names["conv1"] for (_b, _p, names) in s["blocks"]]
            _c2proj = [names["conv2"] for (_b, _p, names) in s["blocks"] if _p]
            _mod0 = _nm2mod_gb.get(_c1names[0]) if _c1names else None
            _Cs = int(getattr(_mod0, "out_channels", 0))
            if _Cs <= 0:
                continue
            _sals = [float(scores[n].float().mean()) for n in _c1names
                     if scores.get(n) is not None and scores[n].numel() > 0]
            _sinfo.append((s["s"], _Cs, len(_c1names), _c1names, _c2proj,
                           float(np.mean(_sals)) if _sals else 1.0))
        _Cs_a = np.array([si[1] for si in _sinfo], dtype=float)
        _ns_a = np.array([si[2] for si in _sinfo], dtype=float)
        _sal_a = np.array([si[5] for si in _sinfo], dtype=float)
        _w = _ns_a * _Cs_a ** 2
        _a = _sal_a / max(1e-9, float(_sal_a.mean()))
        _lam = float(np.sqrt(_w.sum() / max(1e-9, float((_w * _a ** 2).sum()))))
        _r = np.clip(keep_ratio * _a * _lam, per_layer_floor, 1.0)
        _tgt = float((_w * (keep_ratio ** 2)).sum())
        for _ in range(12):
            _cur = float((_w * _r ** 2).sum())
            if abs(_cur - _tgt) / max(1e-9, _tgt) < 0.01:
                break
            _free = _r < 0.999
            if not _free.any():
                break
            _num = _tgt - float((_w[~_free] * _r[~_free] ** 2).sum())
            _den = float((_w[_free] * _r[_free] ** 2).sum())
            if _num <= 0 or _den <= 1e-9:
                break
            _r[_free] = np.clip(_r[_free] * np.sqrt(_num / _den), per_layer_floor, 1.0)
        _stage_k = {}
        for _i, si in enumerate(_sinfo):
            _s_idx, _Cs, _nb, _c1n, _c2p, _ = si
            _ks = max(1, min(_Cs, int(_math.floor(float(_r[_i]) * _Cs))))
            _stage_k[_s_idx] = _ks
            for _n in _c1n + _c2p:
                _scn = scores.get(_n)
                _oc = int(getattr(_nm2mod_gb.get(_n), "out_channels", _Cs))
                _kk = max(1, min(_oc, _ks))
                if _scn is None or _scn.numel() == 0:
                    kept_per_layer[_n] = list(range(_kk))
                else:
                    kept_per_layer[_n] = sorted(int(j) for j in
                        torch.topk(_scn.float(), k=min(_kk, _scn.numel()), largest=True).indices.tolist())
        _r0 = float(_r[0]) if len(_r) else keep_ratio
        _stem_k = max(1, min(stem_out, int(_math.floor(_r0 * stem_out))))
        _scstem = scores.get(stem_name)
        kept_per_layer[stem_name] = (list(range(_stem_k)) if (_scstem is None or _scstem.numel() == 0)
            else sorted(int(j) for j in torch.topk(_scstem.float(), k=min(_stem_k, _scstem.numel()), largest=True).indices.tolist()))
        print(f"[SNIP][GLOBAL-BUDGET] keep_ratio={keep_ratio} per_stage_width="
              f"{[round(float(x),3) for x in _r]} stage_k={_stage_k} stem_k={_stem_k} "
              f"param_proxy_parity={float((_w*_r**2).sum())/max(1e-9,_tgt):.3f}")
    else:
        for name, outc, sc, cost in global_free:
            k = max(1, _math.floor(keep_ratio * outc))
            k = min(k, outc)
            weighted = sc.clone()
            top_k_idx = torch.topk(weighted, k=k, largest=True).indices.tolist()
            kept_per_layer[name] = sorted(int(i) for i in top_k_idx)

        print(f"[SNIP]Per-layer top-k: keep_ratio={keep_ratio}, "
              f"layers={len(global_free)}, "
              f"sample counts: {[(n, len(kept_per_layer.get(n, [])), outc) for n, outc, _, _ in global_free[:3]]}")

    nm2mod = dict(model.named_modules())
    _perblock_active = (_os.environ.get("SNOWFL_SNIP_PERBLOCK", "0") == "1")
    print(f"[SNIP][PERBLOCK] env SNOWFL_SNIP_PERBLOCK={'1' if _perblock_active else '0'} -> conv1 masks = "
          f"{'PER-BLOCK (each block its own saliency, 54 blocks)' if _perblock_active else 'STAGE-CONSISTENT (block-0 copied to all)'}")
    if stage_consistent_conv1 and not _perblock_active:
        for s in stages:
            conv1_names = [names["conv1"] for (_b, _p, names) in s["blocks"]]
            if not conv1_names:
                continue

            outc0 = int(getattr(nm2mod.get(conv1_names[0], None), "out_channels", 0))
            if outc0 <= 0:
                continue
            kept_counts = [len(kept_per_layer.get(n, [])) for n in conv1_names if n in kept_per_layer]
            k_stage = int(np.mean(kept_counts)) if kept_counts else outc0

            sc_first = _layer_score(conv1_names[0], outc0)
            k_stage = max(1, min(k_stage, outc0))
            mask_stage = torch.topk(sc_first, k=k_stage, largest=True, sorted=True).indices.tolist()

            for n in conv1_names:
                kept_per_layer[n] = sorted(int(i) for i in mask_stage)


    if stem_name in kept_per_layer and kept_per_layer[stem_name]:
        masks[stem_name] = sorted(int(i) for i in kept_per_layer[stem_name])
        stage_width_idx = list(masks[stem_name])
    else:
        masks[stem_name] = list(range(stem_out))
        stage_width_idx = list(masks[stem_name])

    print(f"[SNIP]Stem: {len(stage_width_idx)} ch, idx={stage_width_idx[:8]}{'...' if len(stage_width_idx) > 8 else ''}")

    for s in stages:
        for b_idx, is_proj, names in s["blocks"]:
            c1 = names["conv1"]
            c2 = names["conv2"]
            down = names["down"]

            outc1 = int(getattr(nm2mod.get(c1, None), "out_channels", 0)) or scores.get(c1, torch.zeros(0)).numel()
            if outc1 > 0:
                masks[c1] = sorted(int(i) for i in kept_per_layer.get(c1, list(range(outc1))))

            outc2 = int(getattr(nm2mod.get(c2, None), "out_channels", 0)) or scores.get(c2, torch.zeros(0)).numel()
            if outc2 <= 0:
                continue

            if is_proj:
                c2_keep = kept_per_layer.get(c2, list(range(outc2)))
                masks[c2] = sorted(int(i) for i in c2_keep)
                if down is not None:
                    masks[down] = list(masks[c2])
                stage_width_idx = list(masks[c2])
                print(f"[SNIP]{c2} [PROJ]: stage_width_idx={stage_width_idx[:8]}...({len(stage_width_idx)}ch)")
            else:
                masks[c2] = list(stage_width_idx)

    for k in list(masks.keys()):
        masks[k] = sorted(set(int(i) for i in masks[k]))

    return masks

def prune_conv_layer(conv: nn.Conv2d, out_idx: List[int], in_idx: List[int]) -> nn.Conv2d:
    dev, dt = conv.weight.device, conv.weight.dtype
    g = int(conv.groups)

    if g > 1:
        assert len(in_idx) % g == 0, f"in_idx({len(in_idx)}) not divisible by groups({g})"
        assert len(out_idx) % g == 0, f"out_idx({len(out_idx)}) not divisible by groups({g})"

    k = conv.kernel_size
    new_conv = nn.Conv2d(
        in_channels=len(in_idx),
        out_channels=len(out_idx),
        kernel_size=k,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=g,
        bias=(conv.bias is not None),
        padding_mode=getattr(conv, "padding_mode", "zeros"),
        device=dev,
        dtype=dt,
    )

    with torch.no_grad():
        W = conv.weight.index_select(0, torch.as_tensor(out_idx, device=dev)) \
                       .index_select(1, torch.as_tensor(in_idx,  device=dev))
        new_conv.weight.copy_(W.to(dt))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias.index_select(0, torch.as_tensor(out_idx, device=dev)).to(dt))
    return new_conv

def prune_conv_in_channels(conv: nn.Conv2d, in_indices: List[int]) -> nn.Conv2d:
    dev, dt = conv.weight.device, conv.weight.dtype
    new_conv = nn.Conv2d(
        in_channels=len(in_indices),
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=getattr(conv, "padding_mode", "zeros"),
    ).to(device=dev, dtype=dt)

    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[:, in_indices].to(dt).to(dev))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias.to(dt).to(dev))
    return new_conv

def prune_bn_layer(bn: nn.BatchNorm2d, keep_indices: List[int]) -> nn.BatchNorm2d:
    dev, dt = bn.weight.device, bn.weight.dtype
    idx = torch.as_tensor(keep_indices, device=dev, dtype=torch.long)

    new_bn = nn.BatchNorm2d(
        num_features=len(keep_indices),
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
        device=dev, dtype=dt,
    )
    with torch.no_grad():
        if bn.affine:
            new_bn.weight.copy_(bn.weight.index_select(0, idx).to(dt))
            new_bn.bias.copy_(  bn.bias.index_select(0, idx).to(dt))
        if bn.track_running_stats:
            new_bn.running_mean.copy_(bn.running_mean.index_select(0, idx))
            new_bn.running_var.copy_( bn.running_var.index_select(0, idx))
            if hasattr(bn, "num_batches_tracked") and hasattr(new_bn, "num_batches_tracked"):
                new_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new_bn

def _resize_fc_in(fc: nn.Linear, in_features: int) -> nn.Linear:
    dev, dt = fc.weight.device, fc.weight.dtype
    new_fc = nn.Linear(in_features, fc.out_features, bias=(fc.bias is not None)).to(device=dev, dtype=dt)
    with torch.no_grad():
        k = min(fc.in_features, new_fc.in_features)
        if k > 0:
            new_fc.weight[:, :k].copy_(fc.weight[:, :k].to(dt).to(dev))
        if fc.bias is not None:
            new_fc.bias.copy_(fc.bias.to(dt).to(dev))
    return new_fc


def _prune_conv_out_channels(conv: nn.Conv2d, out_indices: List[int]) -> nn.Conv2d:
    dev, dt = conv.weight.device, conv.weight.dtype
    new_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=len(out_indices),
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=getattr(conv, "padding_mode", "zeros"),
    ).to(device=dev, dtype=dt)
    idx = torch.as_tensor(out_indices, device=dev, dtype=torch.long)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.index_select(0, idx).to(dt))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias.index_select(0, idx).to(dt))
    return new_conv


def _narrow_exit_head_to_scale(head: nn.Module, target_width: int, first_conv_idx: int,
                               width_scale: Optional[float] = None):
    from src.models.model_utils import Scaler

    feats = head.features
    if not isinstance(feats, nn.Sequential):
        return

    first_conv = feats[first_conv_idx]
    if not isinstance(first_conv, nn.Conv2d):
        return
    full_w = int(first_conv.out_channels)
    tw = int(target_width)
    if tw >= full_w or tw <= 0:
        return

    keep_out = list(range(tw))
    rate = float(width_scale) if (width_scale is not None) else (float(tw) / float(full_w))
    import os as _os_head
    shared_scaler = nn.Identity() if _os_head.environ.get("SNOWFL_SNIP_NOSCALER", "") == "1" else Scaler(rate)

    new_modules = []
    prev_was_conv = False
    for m in feats:
        if isinstance(m, nn.Conv2d):
            in_w = m.in_channels if m is first_conv else tw
            in_idx = list(range(in_w))
            new_conv = prune_conv_layer(m, keep_out, in_idx)
            new_modules.append(new_conv)
            prev_was_conv = True
            continue
        if isinstance(m, (nn.Identity, Scaler)) and prev_was_conv:
            new_modules.append(shared_scaler)
            prev_was_conv = False
            continue
        if isinstance(m, nn.BatchNorm2d):
            new_modules.append(prune_bn_layer(m, keep_out))
            prev_was_conv = False
            continue
        new_modules.append(m)
        prev_was_conv = False

    head.features = nn.Sequential(*new_modules)
    if hasattr(head, "fc") and isinstance(head.fc, nn.Linear) and head.fc.in_features != tw:
        head.fc = _resize_fc_in(head.fc, tw)


def _first_conv_in_sequential(seq: nn.Sequential) -> Optional[int]:
    for idx, m in enumerate(seq):
        if isinstance(m, nn.Conv2d):
            return idx
    return None

@torch.no_grad()
def _capture_exit_inputs(model: nn.Module, device: torch.device, *, x_sample: Optional[torch.Tensor] = None) -> dict:
    model = model.to(device)
    model.eval()

    if not hasattr(model, "exit_heads"):
        return {}

    class _InputRecorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.cin: Optional[int] = None
        def forward(self, x: torch.Tensor):
            if isinstance(x, torch.Tensor):
                self.cin = int(x.shape[1])
            return x

    original_heads: List[nn.Module] = []
    recorders: List[_InputRecorder] = []
    for i, head in enumerate(model.exit_heads):
        original_heads.append(head)
        rec = _InputRecorder().to(device)
        recorders.append(rec)
        model.exit_heads[i] = rec

    try:
        if x_sample is None:
            x_sample = torch.randn(1, 3, 32, 32, device=device)
        _ = model(x_sample.to(device, non_blocking=True))
        cin_by_idx = {i: r.cin for i, r in enumerate(recorders) if r.cin is not None}
    finally:
        for i, head in enumerate(original_heads):
            model.exit_heads[i] = head

    model.train()
    return cin_by_idx


@torch.no_grad()
def _capture_fc_in_features(model: nn.Module, device: torch.device, *, x_sample: Optional[torch.Tensor] = None) -> Dict[int, int]:
    model.eval()
    fin_by_idx: Dict[int, int] = {}

    def make_hook(i: int):
        def _hook(_mod, inputs):
            x = inputs[0]
            if isinstance(x, torch.Tensor):
                fin_by_idx[i] = int(x.shape[-1])
        return _hook

    handles = []
    for i, head in enumerate(model.exit_heads):
        if hasattr(head, "fc") and isinstance(head.fc, nn.Linear):
            handles.append(head.fc.register_forward_pre_hook(make_hook(i)))

    if x_sample is None:
        x_sample = torch.randn(1, 3, 32, 32, device=device)
    _ = model(x_sample.to(device, non_blocking=True))

    for h in handles:
        h.remove()
    model.train()
    return fin_by_idx


def patch_exit_heads_to_cin_and_fc(
    model: nn.Module,
    device: torch.device,
    *,
    x_sample: Optional[torch.Tensor] = None,
    sample_loader: Optional[Iterable] = None,
    max_per_batch: int = 256,
) -> None:
    if x_sample is None and sample_loader is not None:
        try:
            x, _ = next(iter(sample_loader))
            if x.size(0) > max_per_batch:
                x = x[:max_per_batch]
            x_sample = x.to(device, non_blocking=True)
        except StopIteration:
            pass
        except Exception:
            pass

    cin_by_head = _capture_exit_inputs(model, device, x_sample=x_sample)
    for i, head in enumerate(getattr(model, "exit_heads", [])):
        if not hasattr(head, "features") or not isinstance(head.features, nn.Sequential):
            continue
        fcidx = _first_conv_in_sequential(head.features)
        if fcidx is None:
            continue

        target_cin = cin_by_head.get(i, None)
        if target_cin is None:
            continue

        first_conv: nn.Conv2d = head.features[fcidx]
        cur_cin = first_conv.in_channels
        if target_cin == cur_cin:
            continue

        keep = list(range(min(cur_cin, target_cin)))
        head.features[fcidx] = prune_conv_in_channels(first_conv, keep)

    model.eval()
    with torch.no_grad():
        if x_sample is None:
            x_sample = torch.randn(1, 3, 32, 32, device=device)
        _ = model(x_sample.to(device, non_blocking=True))
    model.train()

    fin_by_head = _capture_fc_in_features(model, device, x_sample=x_sample)
    for i, head in enumerate(getattr(model, "exit_heads", [])):
        if hasattr(head, "fc") and isinstance(head.fc, nn.Linear):
            fin = fin_by_head.get(i, None)
            if fin is not None and fin != head.fc.in_features:
                head.fc = _resize_fc_in(head.fc, fin)


def hard_prune_resnet(
        model: nn.Module,
        masks: Dict[str, IdxLike],
        *,
        patch_sample: Optional[torch.Tensor] = None,
        patch_loader: Optional[Iterable] = None,
        patch_max_per_batch: int = 256,
        skip_deepcopy: bool = False,
        width_scale: Optional[float] = None,
    ) -> nn.Module:
    if not skip_deepcopy:
        model = deepcopy(model)
    device = next(model.parameters()).device

    def to_idx_list(x: Optional[IdxLike], total: int) -> List[int]:
        if x is None:
            return list(range(total))
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().tolist()
        out = [int(i) for i in x if 0 <= int(i) < total]
        return out if out else list(range(total))

    snip_key_index_map = {}

    def _record_conv(key, out_idx, in_idx):
        snip_key_index_map[f"{key}.weight"] = {
            "kind": "conv4d",
            "out_idx": [int(i) for i in out_idx],
            "in_idx":  [int(i) for i in in_idx],
        }

    def _record_conv_bias(key, out_idx):
        snip_key_index_map[f"{key}.bias"] = {
            "kind": "bias1d",
            "out_idx": [int(i) for i in out_idx],
            "in_idx":  None,
        }

    def _record_bn(key, out_idx):
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            snip_key_index_map[f"{key}.{suffix}"] = {
                "kind": "bn1d",
                "out_idx": [int(i) for i in out_idx],
                "in_idx":  None,
            }
        snip_key_index_map[f"{key}.num_batches_tracked"] = {
            "kind": "scalar", "out_idx": None, "in_idx": None,
        }

    _trunk_rate = float(width_scale) if (width_scale is not None) else 1.0
    if "conv1" in masks:
        _full_stem_out = int(model.conv1.out_channels)
        keep_o = to_idx_list(masks["conv1"], model.conv1.out_channels)
        inC = int(model.conv1.in_channels)
        model.conv1 = prune_conv_layer(model.conv1, keep_o, list(range(inC)))
        model.bn1 = prune_bn_layer(model.bn1, keep_o)
        stage_width = len(keep_o)
        stage_width_idx = list(keep_o)
        if width_scale is None and _full_stem_out > 0:
            _trunk_rate = float(stage_width) / float(_full_stem_out)
        _record_conv("conv1", out_idx=keep_o, in_idx=list(range(inC)))
        _record_bn("bn1", out_idx=keep_o)
        print(f"[PRUNE]Stem pruned: {inC}->{stage_width}ch, stage_width_idx={stage_width_idx[:8]}...")
    else:
        stage_width = model.conv1.out_channels
        stage_width_idx = list(range(stage_width))

    blks_to_exit = getattr(model, "blks_to_exit", [])
    exit_tap_map = {}
    for ei, b in enumerate(blks_to_exit):
        exit_tap_map.setdefault(int(b), []).append(ei)
    exit_stage_idx = {}

    blk_idx = 0
    for s_idx, stage in enumerate(model.layers):
        for b_idx, block in enumerate(stage):
            c1_name = f"layers.{s_idx}.{b_idx}.conv1"
            c2_name = f"layers.{s_idx}.{b_idx}.conv2"
            ds_name = f"layers.{s_idx}.{b_idx}.downsample.0" if block.downsample is not None else None

            c1_keep_o = to_idx_list(masks.get(c1_name), block.conv1.out_channels)
            _conv1_in_idx_at_entry = list(stage_width_idx)
            block.conv1 = prune_conv_layer(block.conv1, c1_keep_o, stage_width_idx)
            block.bn1 = prune_bn_layer(block.bn1, c1_keep_o)
            _record_conv(c1_name, out_idx=c1_keep_o, in_idx=_conv1_in_idx_at_entry)
            _record_bn(f"layers.{s_idx}.{b_idx}.bn1", out_idx=c1_keep_o)
            if blk_idx == 0:
                print(f"[PRUNE]First block conv1: keep_in=stage_width_idx={stage_width_idx[:6]}... "
                      f"(NOT [0,1,...,{stage_width-1}])")

            if block.downsample is None:
                pref = to_idx_list(masks.get(c2_name), block.conv2.out_channels)
                if sorted(pref) != sorted(stage_width_idx):
                    print(f"[PRUNE]WARNING: {c2_name} mask={pref[:5]}.. doesn't match "
                          f"stage_width_idx={stage_width_idx[:5]}.. Forcing to stage indices.")
                    c2_keep_o = list(stage_width_idx)
                else:
                    c2_keep_o = pref
                block.conv2 = prune_conv_layer(block.conv2, c2_keep_o, c1_keep_o)
                block.bn2 = prune_bn_layer(block.bn2, c2_keep_o)
                _record_conv(c2_name, out_idx=c2_keep_o, in_idx=c1_keep_o)
                _record_bn(f"layers.{s_idx}.{b_idx}.bn2", out_idx=c2_keep_o)
            else:
                c2_keep_o = to_idx_list(masks.get(c2_name), block.conv2.out_channels)
                block.conv2 = prune_conv_layer(block.conv2, c2_keep_o, c1_keep_o)
                block.bn2 = prune_bn_layer(block.bn2, c2_keep_o)
                _record_conv(c2_name, out_idx=c2_keep_o, in_idx=c1_keep_o)
                _record_bn(f"layers.{s_idx}.{b_idx}.bn2", out_idx=c2_keep_o)

                ds_conv: nn.Conv2d = block.downsample[0]
                ds_bn: nn.BatchNorm2d = block.downsample[1]
                ds_keep_o = to_idx_list(masks.get(ds_name, c2_keep_o), ds_conv.out_channels)
                _ds_in_idx_at_entry = list(stage_width_idx)
                block.downsample[0] = prune_conv_layer(ds_conv, ds_keep_o, stage_width_idx)
                block.downsample[1] = prune_bn_layer(ds_bn, ds_keep_o)
                _record_conv(ds_name, out_idx=ds_keep_o, in_idx=_ds_in_idx_at_entry)
                _record_bn(f"layers.{s_idx}.{b_idx}.downsample.1", out_idx=ds_keep_o)
                stage_width = len(ds_keep_o)
                stage_width_idx = list(ds_keep_o)

            if blk_idx in exit_tap_map:
                for ei in exit_tap_map[blk_idx]:
                    exit_stage_idx[ei] = list(stage_width_idx)
                    print(f"[PRUNE]exit {ei} taps at blk {blk_idx}: "
                          f"stage_width={stage_width}, stage_idx={stage_width_idx[:6]}...")
            blk_idx += 1

    import os as _os_snip
    if _trunk_rate < 0.999 and _os_snip.environ.get("SNOWFL_SNIP_NOSCALER", "") != "1":
        from src.models.model_utils import Scaler as _Scaler
        if hasattr(model, "scaler") and isinstance(getattr(model, "scaler"), nn.Identity):
            model.scaler = _Scaler(_trunk_rate)
        for stage in model.layers:
            for block in stage:
                if hasattr(block, "scaler") and isinstance(getattr(block, "scaler"), nn.Identity):
                    block.scaler = _Scaler(_trunk_rate)

    model = model.to(device)
    _exit_stage_idx_used = {}
    for ei, head in enumerate(getattr(model, "exit_heads", [])):
        if not hasattr(head, "features") or not isinstance(head.features, nn.Sequential):
            continue

        first_conv_idx = None
        for fidx, m in enumerate(head.features):
            if isinstance(m, nn.Conv2d):
                first_conv_idx = fidx
                break
        if first_conv_idx is None:
            continue

        first_conv = head.features[first_conv_idx]
        tap_idx = exit_stage_idx.get(ei)
        if tap_idx is None:
            print(f"[PRUNE]WARNING: exit {ei} has no recorded tap stage_idx, "
                  f"falling back to sequential")
            tap_idx = list(range(stage_width))

        cur_cin = first_conv.in_channels
        valid_tap = [i for i in tap_idx if i < cur_cin]
        if not valid_tap:
            valid_tap = list(range(min(cur_cin, len(tap_idx))))

        if len(valid_tap) != cur_cin:
            head.features[first_conv_idx] = prune_conv_in_channels(first_conv, valid_tap)
            _exit_stage_idx_used[int(ei)] = [int(x) for x in valid_tap]

            _target_w = len(valid_tap)
            _narrow_exit_head_to_scale(head, _target_w, first_conv_idx, width_scale=width_scale)

            _head_conv = head.features[first_conv_idx]
            _head_out = list(range(_head_conv.out_channels))
            _record_conv(
                f"exit_heads.{int(ei)}.features.{first_conv_idx}",
                out_idx=_head_out, in_idx=valid_tap,
            )
            print(f"[PRUNE]exit {ei}: pruned first conv in_channels "
                  f"{cur_cin} -> {len(valid_tap)} using stage_idx={valid_tap[:6]}... "
                  f"| head narrowed to scaled width {_target_w} (+Scaler) "
                  f"[SNIP/SCALE parity]")

    _no_real_data = (patch_sample is None and patch_loader is None)
    if _no_real_data:
        print(f"[PRUNE]No real data - will use random tensor for FC rebuild, "
              f"skip BN recalibration only.")

    model.eval()
    with torch.no_grad():
        x_fc = patch_sample if patch_sample is not None else torch.randn(1, 3, 32, 32, device=device)
        x_fc = x_fc.to(device, non_blocking=True)
        try:
            _ = model(x_fc)
        except Exception as e:
            print(f"[PRUNE]sanity forward failed (expected for fc rebuild): {e}")

    fin_by_head = _capture_fc_in_features(model, device,
                                           x_sample=patch_sample if patch_sample is not None
                                           else torch.randn(1, 3, 32, 32, device=device))
    for ei, head in enumerate(getattr(model, "exit_heads", [])):
        if hasattr(head, "fc") and isinstance(head.fc, nn.Linear):
            fin = fin_by_head.get(ei)
            if fin is not None and fin != head.fc.in_features:
                head.fc = _resize_fc_in(head.fc, fin)
                print(f"[PRUNE]exit {ei}: rebuilt fc in_features -> {fin}")

    model.eval()
    with torch.no_grad():
        if patch_sample is not None:
            _ = model(patch_sample.to(device, non_blocking=True))
        else:
            _ = model(torch.randn(1, 3, 32, 32, device=device))
    model.train()

    setattr(model, "all_state_dict_keys", list(model.state_dict().keys()))
    setattr(model, "trainable_state_dict_keys", [n for n, p in model.named_parameters() if p.requires_grad])

    _pure_snip = __import__("os").environ.get("SNOWFL_SNIP_NO_BN_RECAL", "0") == "1"
    if _pure_snip:
        print("[PRUNE][PURE-SNIP] SNOWFL_SNIP_NO_BN_RECAL=1 -> SKIPPING post-prune BN recal (mask-only SNIP)")
    if not _no_real_data and not _pure_snip:
        try:
            if patch_loader is not None:
                _arg = patch_loader
                _log_tag = "[PRUNE][index-loader] "
            elif patch_sample is not None:
                _arg = (patch_sample, torch.zeros(1, dtype=torch.long, device=device))
                _log_tag = "[PRUNE][index-tuple] "
            else:
                _arg = None
            if _arg is not None:
                recalibrate_bn(
                    model,
                    _arg,
                    device=device,
                    num_batches=150,
                    max_per_batch=256,
                    reset_running_stats=False,
                    log_prefix=_log_tag,
                )
        except Exception as e:
            print(f"[PRUNE] BN recalibration skipped: {e}")
    setattr(model, "_exit_stage_idx", dict(_exit_stage_idx_used))
    setattr(model, "_snip_exit_tap_source", "hard_prune_resnet.exit_stage_idx")
    if _exit_stage_idx_used:
        _preview = {k: v[:6] for k, v in _exit_stage_idx_used.items()}
        print(f"[PRUNE] attached model._exit_stage_idx: {_preview}")
    setattr(model, "_snip_key_index_map", dict(snip_key_index_map))
    setattr(model, "_snip_key_index_map_source", "hard_prune_resnet")
    if snip_key_index_map:
        _n_conv = sum(1 for v in snip_key_index_map.values() if v["kind"] == "conv4d")
        _n_bn   = sum(1 for v in snip_key_index_map.values() if v["kind"] == "bn1d")
        _n_bias = sum(1 for v in snip_key_index_map.values() if v["kind"] == "bias1d")
        print(f"[PRUNE]attached model._snip_key_index_map: "
              f"{len(snip_key_index_map)} keys ({_n_conv} conv4d, {_n_bn} bn1d, {_n_bias} bias1d)")
    return model.to(device)


def estimate_gru_lm_macs_params(model, seq_len: int, batch_size: int = 1, time_distributed_head: bool = False):
    V = int(getattr(model, "vocab_size"))
    E = int(getattr(model, "embed_dim"))
    L = int(getattr(model, "num_layers"))

    B = int(batch_size)
    T = int(seq_len)

    _gl = getattr(model, "gru_layers", None)
    if _gl is not None and len(_gl) > 0:
        Hs = [int(g.hidden_size) for g in _gl]
    else:
        _H = int(getattr(model, "hidden_dim"))
        Hs = [_H] * max(1, L)
    H_last = Hs[-1]

    params_embed = V * E
    params_head  = H_last * V + V
    params_gru = 0
    macs_gru   = 0
    for k, Hk in enumerate(Hs):
        in_k = E if k == 0 else Hs[k - 1]
        params_gru += 3*Hk*in_k + 3*Hk*Hk + 6*Hk
        macs_gru   += B * T * (3*(in_k*Hk + Hk*Hk))
    total_params = params_embed + params_gru + params_head

    head_tokens = (T if time_distributed_head else 1)
    macs_head = B * head_tokens * H_last * V

    total_macs = macs_gru + macs_head
    return total_macs, total_params


def compare_flops_and_params(
    model: nn.Module,
    input_size=(3, 32, 32),
    device: str = "cpu",
    batch_size: int = 1,
    default_seq_len: int = 80,
    use_analytic_for_rnn: bool = True,
):
    is_seq = any(isinstance(m, nn.Embedding) for m in model.modules())
    if is_seq and use_analytic_for_rnn:
        T = int(getattr(model, "seq_len", default_seq_len))
        time_dist = any(getattr(h, "last_token_only", True) is False
                        for h in getattr(model, "exit_heads", []))
        macs, params = estimate_gru_lm_macs_params(model, seq_len=T,
                                                   batch_size=batch_size,
                                                   time_distributed_head=time_dist)
        return f"{macs/1e6:.2f} MMac", f"{params/1e6:.2f} M"
    from ptflops import get_model_complexity_info
    model_was_train, last_exit = model.training, getattr(model, "last_exit_only", False)
    model.eval().to(device); setattr(model, "last_exit_only", True)
    try:
        def _ctor(shape):
            import torch
            return torch.zeros((batch_size, *shape), device=device)
        flops, params = get_model_complexity_info(
            model, input_size, print_per_layer_stat=False, verbose=False, input_constructor=_ctor
        )
        return flops, params
    finally:
        setattr(model, "last_exit_only", last_exit)
        model.train(model_was_train)

def ____compare_flops_and_params(model: nn.Module, input_size=(3, 32, 32), device: str = "cpu"):
    model.eval()
    model.to(device)

    was_last = getattr(model, "last_exit_only", False)
    setattr(model, "last_exit_only", True)

    try:
        with torch.no_grad():
            flops, params = get_model_complexity_info(
                model, input_size, print_per_layer_stat=False, verbose=False
            )
        return flops, params
    except Exception as e:
        print(f"FLOPs calculation failed: {e}")
        return None, None
    finally:
        setattr(model, "last_exit_only", was_last)
        model.train()
