from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Iterable, Optional, List

def _resolve_exit_layers(
    num_layers: int,
    ee_layer_locations: Optional[Iterable[int]] = None,
    blks_to_exit: Optional[Iterable[int]] = None,
    no_of_exits: Optional[int] = None,
    exits_every_k: Optional[int] = None,
    exits_count: Optional[int] = None,
    allow_dup_exits: bool = False,
    ee_zero_based: Optional[bool] = None,
) -> List[int]:
    L = int(num_layers)
    assert L >= 1, "num_layers must be >= 1"

    src = ee_layer_locations if ee_layer_locations is not None else blks_to_exit
    exits: List[int] = []

    def _push(v: int):
        if 0 <= v < L and (len(exits) == 0 or exits[-1] != v):
            exits.append(v)

    if src is not None:
        seen = set()
        _vals = [int(v) for v in src]
        if ee_zero_based is None:
            _one_based = 0 not in [v for v in _vals if v >= 0]
        else:
            _one_based = not bool(ee_zero_based)
        for v in _vals:
            if v == -1:
                v = L - 1
            elif _one_based and 1 <= v <= L:
                v = v - 1
            if 0 <= v < L and (allow_dup_exits or v not in seen):
                exits.append(v)
                seen.add(v)

    if not exits and exits_every_k is not None and exits_every_k > 0:
        k = int(exits_every_k)
        start = min(L - 1, max(0, k - 1))
        for idx in range(start, L, k):
            _push(idx)

    if not exits and exits_count is not None and exits_count > 0:
        N = int(exits_count)
        if N == 1:
            _push(L - 1)
        else:
            for j in range(N):
                pos = round(j * (L - 1) / (N - 1))
                _push(int(pos))

    if not exits:
        for i in range(L):
            _push(i)

    if exits[-1] != (L - 1):
        exits[-1] = L - 1

    if no_of_exits is not None:
        exits = exits[: int(no_of_exits)]

    if allow_dup_exits:
        return exits if exits else [L - 1]
    out, seen = [], set()
    for v in exits:
        if v not in seen:
            out.append(v); seen.add(v)

    return out if out else [L - 1]

class SequenceExitHead(nn.Module):
    def __init__(self, hidden_dim: int, vocab_size: int, dropout: float = 0.0,
                 use_ln: bool = False, last_token_only: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim) if use_ln else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.fc   = nn.Linear(hidden_dim, vocab_size, bias=True)
        self.last_token_only = bool(last_token_only)

    def forward(self, x: torch.Tensor, mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        x = self.norm(x)
        if mod is not None:
            _s, _b = mod
            x = x * _s + _b
        x = self.drop(x)

        if x.dim() == 2:
            return self.fc(x)

        if self.last_token_only:
            return self.fc(x[:, -1, :])

        B, T, H = x.shape
        return self.fc(x.reshape(B * T, H)).reshape(B, T, -1)


class _GRUTierMod(nn.Module):
    def __init__(self, hidden_per_layer: Sequence[int], hidden_per_head: Sequence[int]):
        super().__init__()
        self.ls = nn.ParameterList([nn.Parameter(torch.ones(int(h)))  for h in hidden_per_layer])
        self.lb = nn.ParameterList([nn.Parameter(torch.zeros(int(h))) for h in hidden_per_layer])
        self.es = nn.ParameterList([nn.Parameter(torch.ones(int(h)))  for h in hidden_per_head])
        self.eb = nn.ParameterList([nn.Parameter(torch.zeros(int(h))) for h in hidden_per_head])


class GRUEarlyExitLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        head_dropout: float = 0.0,
        tie_final_weights: bool = False,
        last_exit_only: bool = False,
        pad_idx: int = 0,
        ee_layer_locations: Optional[Iterable[int]] = None,
        no_of_exits: Optional[int] = None,
        blks_to_exit: Optional[Iterable[int]] = None,
        exits_every_k: Optional[int] = None,
        exits_count: Optional[int] = None,
        allow_dup_exits: bool = False,
        ee_zero_based: Optional[bool] = None,
        pertier_ln: Optional[str] = None,
        num_tiers: int = 4,
        **kwargs,
    ) -> None:
        super().__init__()
        assert num_layers >= 1, "num_layers must be >= 1"

        self.vocab_size = int(vocab_size)
        self.embed_dim  = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        _depth = kwargs.get('depth', None)
        if _depth is not None:
            try:
                _d = int(_depth)
                if _d >= 1:
                    self.num_layers = min(self.num_layers, _d)
            except (TypeError, ValueError):
                pass

        _wsc = kwargs.get('width_scale', None)
        if _wsc is not None:
            try:
                _w = float(_wsc)
                if 0.0 < _w < 1.0:
                    self.hidden_dim = max(1, int(round(_w * self.hidden_dim)))
            except (TypeError, ValueError):
                pass

        self.pad_idx    = int(pad_idx)

        raw_exits = ee_layer_locations if ee_layer_locations is not None else blks_to_exit

        if raw_exits is None:
            exits = list(range(self.num_layers))
        else:
            exits = []
            seen = set()
            for v in raw_exits:
                v = int(v)
                if v == -1:
                    v = self.num_layers - 1
                elif 1 <= v <= self.num_layers:
                    v = v - 1
                if 0 <= v < self.num_layers and v not in seen:
                    exits.append(v)
                    seen.add(v)

            if not exits:
                exits = [self.num_layers - 1]

        if no_of_exits is not None:
            exits = exits[: int(no_of_exits)]

        if self.num_layers > 0:
            if not exits:
                exits = [self.num_layers - 1]
            else:
                exits[-1] = self.num_layers - 1

        self.blks_to_exit: List[int] = _resolve_exit_layers(
            self.num_layers,
            ee_layer_locations=ee_layer_locations,
            blks_to_exit=blks_to_exit,
            no_of_exits=no_of_exits,
            exits_every_k=exits_every_k,
            exits_count=exits_count,
            allow_dup_exits=allow_dup_exits,
            ee_zero_based=ee_zero_based,
        )

        self.no_of_exits: int = len(self.blks_to_exit)

        self.layers = [list(range(self.num_layers))]

        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=self.pad_idx)

        self.gru_layers = nn.ModuleList()
        in_dim = self.embed_dim
        for _ in range(self.num_layers):
            self.gru_layers.append(nn.GRU(input_size=in_dim, hidden_size=self.hidden_dim, num_layers=1, batch_first=True))
            in_dim = self.hidden_dim

        self._exit_layers: List[int] = list(self.blks_to_exit)
        import os as _os_ln
        _head_ln = kwargs.get("head_ln", None)
        if _head_ln is None:
            _head_ln = kwargs.get("use_ln", None)
        if _head_ln is None:
            _head_ln = _os_ln.environ.get("SNOWFL_GRU_HEAD_LN", "0") == "1"
        if isinstance(_head_ln, str):
            _head_ln = _head_ln.strip().lower() in ("1", "true", "yes", "on")
        self.head_ln = bool(_head_ln)
        self.exit_heads = nn.ModuleList([
            SequenceExitHead(self.hidden_dim, self.vocab_size, dropout=head_dropout,
                             use_ln=self.head_ln, last_token_only=False)
            for _ in self._exit_layers
        ])

        _tier_ws = 1.0
        try:
            if _wsc is not None:
                _tier_ws = float(_wsc)
        except (TypeError, ValueError):
            _tier_ws = 1.0
        self.width_scale = float(_tier_ws)
        self.tie_final_weights = bool(tie_final_weights)
        if self.tie_final_weights and len(self.exit_heads) > 0:
            if self.width_scale != 1.0:
                self.tie_final_weights = False
            elif self.exit_heads[-1].fc.weight.shape == self.embedding.weight.shape:
                self.exit_heads[-1].fc.weight = self.embedding.weight
            else:
                self.tie_final_weights = False

        self.last_exit_only: bool = bool(last_exit_only)
        self.active_exit: Optional[int] = None

        _pm = pertier_ln if pertier_ln is not None else kwargs.get("pertier_ln", None)
        if _pm is None:
            _pm = _os_ln.environ.get("SNOWFL_PERTIER_LN", "off")
        _pm = str(_pm).strip().lower()
        _pm = {"0": "off", "1": "all", "2": "exits", "false": "off", "true": "all"}.get(_pm, _pm)
        if _pm not in ("off", "exits", "all"):
            raise ValueError(f"SNOWFL_PERTIER_LN must be off|exits|all|0|1|2, got {_pm!r}")
        self.pertier_ln_mode = _pm
        self.num_tiers = int(num_tiers)
        self.tier_id = self.no_of_exits - 1
        if self.pertier_ln_mode != "off":
            _n_ln = sum(1 for m in self.modules() if isinstance(m, nn.LayerNorm))
            if _n_ln == 0:
                raise RuntimeError(
                    f"[PERTIER-LN] SNOWFL_PERTIER_LN={self.pertier_ln_mode} but this GRU has "
                    f"ZERO nn.LayerNorm modules -> the per-tier norm modulation has NOTHING to "
                    f"modulate and would be a SILENT NO-OP. Enable the LayerNorm too "
                    f"(models.net.args.head_ln=True / SNOWFL_GRU_HEAD_LN=1)."
                )
            if not (0 <= self.tier_id < self.num_tiers):
                raise RuntimeError(
                    f"[PERTIER-LN] tier_id={self.tier_id} out of range [0,{self.num_tiers}) "
                    f"-> two tiers would share a copy."
                )
            _h_layer = [int(g.hidden_size) for g in self.gru_layers]
            _h_head = [int(self.gru_layers[li].hidden_size) for li in self._exit_layers]
            self.tier_mod = nn.ModuleList([
                _GRUTierMod(_h_layer, _h_head) for _ in range(self.num_tiers)
            ])
            print(
                f"[PERTIER-LN] backbone=GRU tier={self.tier_id}/{self.num_tiers} "
                f"mode={self.pertier_ln_mode} layers={len(_h_layer)} heads={len(_h_head)} "
                f"hidden_per_layer={_h_layer} (LN modules={_n_ln}; identity-init)",
                flush=True,
            )

        self.all_state_dict_keys = list(self.state_dict().keys())
        self.trainable_state_dict_keys = [n for n, p in self.named_parameters() if p.requires_grad]

        self.expects_token_ids = True
        self.input_dtype = torch.long
        self.input_kind = "tokens"

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        return_h: bool = False,
    ):
        if isinstance(x, (tuple, list)):
            if len(x) >= 1 and torch.is_tensor(x[0]):
                if len(x) >= 2 and h0 is None and torch.is_tensor(x[1]):
                    h0 = x[1]
                x = x[0]
            elif len(x) == 1 and isinstance(x[0], (tuple, list)) and len(x[0]) >= 1 and torch.is_tensor(x[0][0]):
                inner = x[0]
                if len(inner) >= 2 and h0 is None and torch.is_tensor(inner[1]):
                    h0 = inner[1]
                x = inner[0]

        if x.dim() != 2:
            raise ValueError(f"expected token ids of shape (B, T); got {tuple(x.shape)}")

        B, T = x.shape
        if x.dtype != torch.long:
            x = x.long()
        x = x.clamp_(0, self.vocab_size - 1)
        emb = self.embedding(x)

        outs: List[torch.Tensor] = []
        h_all = []

        h_prev = emb
        head_ptr = 0
        _tm = getattr(self, "tier_mod", None)
        tm = _tm[int(self.tier_id)] if _tm is not None else None
        trunk_on = (tm is not None and getattr(self, "pertier_ln_mode", "off") == "all")
        for li, gru in enumerate(self.gru_layers):
            h0i = None
            if h0 is not None and h0.dim() == 3 and h0.size(0) >= (li + 1):
                h0i = h0[li:li+1]

            y, h_last = gru(h_prev, h0i)
            h_all.append(h_last)

            if trunk_on:
                y = y * tm.ls[li] + tm.lb[li]

            while head_ptr < len(self._exit_layers) and self._exit_layers[head_ptr] == li:
                _mod = (tm.es[head_ptr], tm.eb[head_ptr]) if tm is not None else None
                logits = self.exit_heads[head_ptr](y, mod=_mod)
                if not isinstance(logits, torch.Tensor):
                    raise RuntimeError("exit head did not return a Tensor")
                outs.append(logits)
                head_ptr += 1

            if li < self.num_layers - 1:
                p = float(getattr(self, "_inter_drop_p", 0.0))
                h_prev = F.dropout(y, p=p, training=self.training) if p > 0 else y
            else:
                h_prev = y

        if return_h:
            h_stack = torch.cat(h_all, dim=0) if len(h_all) > 0 else None

        if self.active_exit is not None:
            out = outs[int(self.active_exit)]
            return (out, h_stack) if return_h else out

        if self.last_exit_only:
            out = outs[-1]
            return (out, h_stack) if return_h else out

        return (outs, h_stack) if return_h else outs

def exit_shakespeare_gru(
    *,
    vocab_size: int,
    embed_dim: Optional[int] = None,
    embedding_dim: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    hidden_size: Optional[int] = None,
    num_layers: int = 4,
    dropout: float = 0.1,
    head_dropout: float = 0.0,
    tie_final_weights: Optional[bool] = None,
    tie_weights: Optional[bool] = None,
    last_exit_only: bool = False,
    pad_idx: int = 0,
    ee_layer_locations: Optional[Iterable[int]] = None,
    blks_to_exit: Optional[Iterable[int]] = None,
    no_of_exits: Optional[int] = None,
    exits_every_k: Optional[int] = None,
    exits_count: Optional[int] = None,
    width_scale: float = 1.0,
    device: Optional[Union[str, torch.device]] = None,
    **kwargs,
) -> GRUEarlyExitLM:
    E = embed_dim if embed_dim is not None else embedding_dim
    H = hidden_dim if hidden_dim is not None else hidden_size
    if E is None: E = 32
    if H is None: H = 64
    tie = tie_final_weights if tie_final_weights is not None else bool(tie_weights) if tie_weights is not None else False

    net = GRUEarlyExitLM(
        vocab_size=int(vocab_size),
        embed_dim=int(E),
        hidden_dim=int(H),
        num_layers=int(num_layers),
        dropout=float(dropout),
        head_dropout=float(head_dropout),
        tie_final_weights=bool(tie),
        last_exit_only=bool(last_exit_only),
        pad_idx=int(pad_idx),
        ee_layer_locations=ee_layer_locations,
        blks_to_exit=blks_to_exit,
        no_of_exits=no_of_exits,
        exits_every_k=exits_every_k,
        exits_count=exits_count,
        width_scale=float(width_scale),
        **kwargs,
    )
    if device is not None:
        net = net.to(device)
    return net
