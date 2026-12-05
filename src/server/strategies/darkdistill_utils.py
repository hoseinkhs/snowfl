from __future__ import annotations

import copy
import logging
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class DifficultyGenerator(nn.Module):
    def __init__(
        self,
        num_classes: int,
        out_shape: Sequence[int],
        *,
        d_eps: Optional[int] = None,
        d_h: int = 1000,
        output_activation: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.out_shape: Tuple[int, ...] = tuple(int(s) for s in out_shape)
        self.d_eps = int(d_eps) if d_eps is not None else int(num_classes)
        self.d_h = int(d_h)
        self.d_r = int(np.prod(self.out_shape))

        in_dim = self.num_classes + 1 + self.d_eps
        self.fc1 = nn.Linear(in_dim, self.d_h)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(self.d_h, self.d_r)

        self.output_activation = output_activation
        if output_activation in (None, "", "none", "identity"):
            self.out_act = nn.Identity()
        elif output_activation == "tanh":
            self.out_act = nn.Tanh()
        elif output_activation == "sigmoid":
            self.out_act = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown output_activation={output_activation!r}")

    def forward(
        self,
        y_onehot: torch.Tensor,
        d: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        if d.dim() == 1:
            d = d.unsqueeze(1)
        z = torch.cat([y_onehot.float(), d.float(), eps.float()], dim=1)
        h = self.act(self.fc1(z))
        out = self.out_act(self.fc2(h))
        return out.view(-1, *self.out_shape)

    @torch.no_grad()
    def _sample_conditions(
        self,
        y: torch.Tensor,
        d: torch.Tensor,
        eps: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = y.to(device).long().view(-1)
        y_onehot = F.one_hot(y, num_classes=self.num_classes).float()
        d = d.to(device).float().view(-1)
        if eps is None:
            eps = torch.randn(y.shape[0], self.d_eps, device=device)
        else:
            eps = eps.to(device).float()
        return y_onehot, d, eps

    def sample(
        self,
        y: torch.Tensor,
        d: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        y_onehot, d, eps = self._sample_conditions(y, d, eps, device)
        return self.forward(y_onehot, d, eps)


def quantize_difficulty(
    loss_vals: Union[np.ndarray, torch.Tensor, Sequence[float]],
    c: int,
    r: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = (
        loss_vals.detach().cpu().numpy()
        if torch.is_tensor(loss_vals)
        else np.asarray(loss_vals, dtype=np.float64)
    )
    arr = arr.astype(np.float64).reshape(-1)
    r = int(r)
    c = int(c)
    assert r >= 1, "r (num bins) must be >= 1"
    assert c >= 2, "c (num classes) must be >= 2"

    upper = math.log(c)
    edges = np.linspace(0.0, upper, r + 1)
    lower_edges = edges[:-1]
    width = upper / r

    n = arr.shape[0]
    if n == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            np.zeros(r, dtype=np.float64),
        )

    with np.errstate(invalid="ignore", divide="ignore"):
        idx = (
            np.floor(arr / width).astype(np.int64)
            if width > 0
            else np.zeros(n, dtype=np.int64)
        )
    idx = np.clip(idx, 0, r - 1)

    bin_lower = lower_edges[idx]

    hist = np.bincount(idx, minlength=r).astype(np.float64)
    hist = hist / hist.sum()

    return idx, bin_lower, hist


def _pdist(
    feat: torch.Tensor, squared: bool = False, eps: float = 1e-12
) -> torch.Tensor:
    prod = torch.mm(feat, feat.t())
    norm = prod.diag().unsqueeze(1)
    res = (norm + norm.t() - 2.0 * prod).clamp(min=0)
    if not squared:
        res = res.clamp(min=eps).sqrt()
    res = res.clone()
    res[range(len(feat)), range(len(feat))] = 0
    return res


def rkd_loss(
    F_T: torch.Tensor,
    F_S: torch.Tensor,
    delta: float = 1.0,
    use_angle: bool = True,
) -> torch.Tensor:
    if F_T.dim() != 2:
        F_T = F_T.reshape(F_T.shape[0], -1)
    if F_S.dim() != 2:
        F_S = F_S.reshape(F_S.shape[0], -1)

    N = F_S.shape[0]
    if N < 2:
        return F_S.sum() * 0.0

    with torch.no_grad():
        t_d = _pdist(F_T, squared=False)
        mean_td = t_d[t_d > 0].mean()
        if torch.isfinite(mean_td) and mean_td > 0:
            t_d = t_d / mean_td

    s_d = _pdist(F_S, squared=False)
    mean_sd = s_d[s_d > 0].mean()
    if torch.isfinite(mean_sd) and mean_sd > 0:
        s_d = s_d / mean_sd

    loss_d = F.smooth_l1_loss(s_d, t_d, beta=float(delta))

    if not use_angle:
        return loss_d

    def _angle(feat: torch.Tensor) -> torch.Tensor:
        sub = feat.unsqueeze(0) - feat.unsqueeze(
            1
        )
        norm = F.normalize(sub, p=2, dim=2)
        ang = torch.bmm(norm, norm.transpose(1, 2)).view(-1)
        return ang

    with torch.no_grad():
        t_a = _angle(F_T)
    s_a = _angle(F_S)
    loss_a = F.smooth_l1_loss(s_a, t_a, beta=float(delta))

    return loss_d + loss_a


def exit_pair_weight_mu(
    diff_T_per_exit: Sequence[Union[np.ndarray, torch.Tensor, Sequence[float]]],
    diff_S_per_exit: Sequence[Union[np.ndarray, torch.Tensor, Sequence[float]]],
    negate: bool = True,
) -> torch.Tensor:
    def _mean_abs_dist(a, b) -> float:
        a = np.asarray(
            a.detach().cpu().numpy() if torch.is_tensor(a) else a, dtype=np.float64
        ).reshape(-1)
        b = np.asarray(
            b.detach().cpu().numpy() if torch.is_tensor(b) else b, dtype=np.float64
        ).reshape(-1)
        if a.size == 0 or b.size == 0:
            return 0.0
        return float(np.abs(a.reshape(-1, 1) - b.reshape(1, -1)).mean())

    m = len(diff_T_per_exit)
    mp1 = len(diff_S_per_exit)
    dist = torch.zeros(m, mp1, dtype=torch.float64)
    for i in range(m):
        for j in range(mp1):
            dist[i, j] = _mean_abs_dist(diff_T_per_exit[i], diff_S_per_exit[j])

    logits = (-dist) if negate else dist
    mu = torch.softmax(logits, dim=1)
    return mu


def infer_backbone(strategy) -> str:
    bb = getattr(strategy, "dd_backbone", None)
    if bb:
        bb = str(bb).lower()
        if bb in ("resnet", "vit", "gru"):
            return bb
    cls = ""
    try:
        cls = str(getattr(strategy.net_config, "class", "")).lower()
    except Exception:
        cls = ""
    if ("vit" in cls) or ("vim" in cls) or ("deit" in cls):
        return "vit"
    if ("gru" in cls) or ("shakespeare" in cls) or ("lstm" in cls):
        return "gru"
    return "resnet"


def build_intermediate_model(
    strategy,
    tier_m: int,
    state_dict: Dict[str, Union[np.ndarray, torch.Tensor]],
) -> nn.Module:
    from src.utils import get_func_from_config

    backbone = infer_backbone(strategy)
    exit_i = int(tier_m) - 1
    arch_fn = get_func_from_config(strategy.net_config)
    net_args = copy.deepcopy(strategy.net_config.args)

    resolved = getattr(strategy, "_resolved_blks", None) or list(strategy.blks_to_exit)
    blk_to = int(resolved[exit_i])

    if backbone == "gru":
        net_args["num_layers"] = tier_m
        net_args["depth"] = tier_m
        net_args.pop("ee_layer_locations", None)
        net_args.pop("blks_to_exit", None)
        net_args["no_of_exits"] = tier_m
        net_args["last_exit_only"] = False
        model = arch_fn(device="cpu", **net_args)
    else:
        net_args["depth"] = blk_to + 1
        net_args["blks_to_exit"] = list(resolved[: exit_i + 1])
        net_args["no_of_exits"] = exit_i + 1
        try:
            net_args["width_scale"] = float(strategy.width_scaling[exit_i])
        except Exception:
            net_args["width_scale"] = 1.0
        net_args["last_exit_only"] = False
        if backbone == "vit":
            net_args["ee_layer_locations"] = list(resolved[: exit_i + 1])
        model = arch_fn(device="cpu", **net_args)

    _narrow_fix = (
        os.environ.get("SNOWFL_DD_NARROW_LOAD", "1") not in ("0", "off", "false")
        and backbone in ("resnet", "vit")
    )

    model_sd = model.state_dict()
    new_sd = {}
    _sliced: List[str] = []
    _skipped: List[str] = []
    for k, v in state_dict.items():
        if k not in model_sd:
            continue
        t = v.detach().cpu() if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))
        tgt = model_sd[k]
        if list(t.shape) == list(tgt.shape):
            new_sd[k] = t.to(tgt.dtype)
            continue
        if (
            _narrow_fix
            and t.dim() == tgt.dim()
            and t.dim() > 0
            and all(int(ts) >= int(gs) for ts, gs in zip(t.shape, tgt.shape))
        ):
            region = tuple(slice(0, int(gs)) for gs in tgt.shape)
            new_sd[k] = t[region].contiguous().to(tgt.dtype)
            _sliced.append(k)
        else:
            _skipped.append(k)

    if _sliced:
        logger.info(
            "[DD-NARROW-LOAD][%s][tier_m=%d] prefix-sliced %d full-width key(s) into the "
            "narrow theta_m (width_scale=%.4g); %d still unloadable. Without this, theta_m "
            "would be at RANDOM INIT and exit %d's head would never learn.",
            backbone, int(tier_m), len(_sliced),
            float(net_args.get("width_scale", 1.0)), len(_skipped), exit_i,
        )
    if _skipped:
        logger.warning(
            "[DD-NARROW-LOAD][%s][tier_m=%d] %d key(s) could NOT be loaded into theta_m "
            "(shape mismatch, no safe prefix slice) -> they remain at RANDOM INIT: %s",
            backbone, int(tier_m), len(_skipped), _skipped[:8],
        )

    model.load_state_dict(new_sd, strict=False)
    model.eval()
    return model


class ExitFeatureExtractor:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._raw: Dict[int, Tuple[torch.Tensor, str]] = {}

    def _make_hook(self, idx: int, kind: str):
        def hook(_module, inp):
            self._raw[idx] = (inp[0], kind)
            return None

        return hook

    @staticmethod
    def _reduce(t: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "gru_head" and t.dim() == 3:
            return t[:, -1, :]
        if t.dim() == 3:
            return t[:, -1, :]
        return t

    @property
    def features(self) -> Dict[int, torch.Tensor]:
        return {i: self._reduce(v, k) for i, (v, k) in self._raw.items()}

    def __enter__(self) -> "ExitFeatureExtractor":
        self._raw = {}
        heads = getattr(self.model, "exit_heads", None)
        if heads is None:
            return self
        for i, head in enumerate(heads):
            fc = getattr(head, "fc", None)
            is_seq_head = isinstance(fc, nn.Linear) and (
                hasattr(head, "last_token_only") or hasattr(head, "norm")
            )
            if is_seq_head:
                self._handles.append(
                    head.register_forward_pre_hook(self._make_hook(i, "gru_head"))
                )
            elif isinstance(fc, nn.Linear):
                self._handles.append(
                    fc.register_forward_pre_hook(self._make_hook(i, "fc"))
                )
            elif isinstance(head, nn.Linear):
                self._handles.append(
                    head.register_forward_pre_hook(self._make_hook(i, "linear"))
                )
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
