from __future__ import annotations

from typing import Iterable, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.model_utils import trunc_normal_
from src.models.accumulator_nets import Ree
from src.models.shakespeare_gru_exit import GRUEarlyExitLM


class _GRUWriteback(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.to_hidden = nn.Linear(dim, hidden)
        nn.init.zeros_(self.to_hidden.weight)
        nn.init.zeros_(self.to_hidden.bias)

    def forward(self, token_bt: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, T, H = y.shape
        add = self.to_hidden(token_bt).reshape(B, T, H)
        return y + add


class ReeFLGRUEarlyExit(GRUEarlyExitLM):
    def __init__(
        self,
        *,
        accumulator_cfg: Optional[dict] = None,
        modulation: bool = False,
        accumulator_dim: int = 256,
        accumulator_max_tokens: int = 4,
        base_model: str = "resnet",
        freeze_base: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.modulation = bool(modulation)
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
        acc_num_classes = int(acc_args.pop("num_classes", self.vocab_size))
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
            [nn.Linear(int(self.hidden_dim), d) for _ in range(n_exits)]
        )
        for lin in self.exit_proj:
            trunc_normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

        self.writeback = nn.ModuleList()
        if self.modulation:
            self.writeback = nn.ModuleList(
                [_GRUWriteback(d, int(self.hidden_dim)) for _ in range(max(0, n_exits - 1))]
            )

        self.exit_heads = nn.ModuleList([nn.Identity() for _ in range(n_exits)])

        if freeze_base:
            trainable_prefixes = ("accumulator", "exit_proj", "writeback")
            for name, p in self.named_parameters():
                if not name.startswith(trainable_prefixes):
                    p.requires_grad = False

        self.all_state_dict_keys = list(self.state_dict().keys())
        self.trainable_state_dict_keys = [
            n for n, p in self.named_parameters() if p.requires_grad
        ]
        self.active_exit: Optional[int] = None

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

        outs: List[Optional[torch.Tensor]] = []
        h_all = []
        tokens: List[torch.Tensor] = []

        h_prev = emb
        head_ptr = 0
        for li, gru in enumerate(self.gru_layers):
            h0i = None
            if h0 is not None and h0.dim() == 3 and h0.size(0) >= (li + 1):
                h0i = h0[li:li + 1]

            y, h_last = gru(h_prev, h0i)
            h_all.append(h_last)

            while head_ptr < len(self._exit_layers) and self._exit_layers[head_ptr] == li:
                i = head_ptr
                Hh = y.shape[-1]
                y_flat = y.reshape(B * T, Hh)
                token_i = self.exit_proj[i](y_flat)[:, None, :]
                tokens.append(token_i)

                seq = torch.cat(tokens, dim=1)
                mod = self.accumulator(seq)
                logit = self.accumulator.head(mod[:, 0] + seq[:, -1])
                outs.append(logit.reshape(B, T, -1))

                if self.modulation and i < len(self.writeback):
                    y = self.writeback[i](mod[:, -1], y)
                head_ptr += 1

            if li < self.num_layers - 1:
                p = float(getattr(self, "_inter_drop_p", 0.0))
                h_prev = F.dropout(y, p=p, training=self.training) if p > 0 else y
            else:
                h_prev = y

        h_stack = None
        if return_h:
            h_stack = torch.cat(h_all, dim=0) if len(h_all) > 0 else None

        valid = [o for o in outs if o is not None]

        if self.active_exit is not None:
            out = valid[int(self.active_exit)]
            return (out, h_stack) if return_h else out

        if self.last_exit_only:
            out = valid[-1] if valid else None
            return (out, h_stack) if return_h else out

        return (valid, h_stack) if return_h else valid


def reefl_gru_template(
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
    accumulator: Optional[dict] = None,
    modulation: bool = False,
    accumulator_dim: int = 256,
    accumulator_max_tokens: int = 4,
    base_model: str = "resnet",
    freeze_base: bool = False,
    **kwargs,
) -> ReeFLGRUEarlyExit:
    E = embed_dim if embed_dim is not None else embedding_dim
    H = hidden_dim if hidden_dim is not None else hidden_size
    if E is None: E = 32
    if H is None: H = 64
    tie = (
        tie_final_weights if tie_final_weights is not None
        else bool(tie_weights) if tie_weights is not None
        else False
    )

    if "freeze_base_model" in kwargs and kwargs["freeze_base_model"] is not None:
        freeze_base = bool(kwargs["freeze_base_model"])

    model = ReeFLGRUEarlyExit(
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
        accumulator_cfg=(dict(accumulator) if accumulator is not None else None),
        modulation=modulation,
        accumulator_dim=accumulator_dim,
        accumulator_max_tokens=accumulator_max_tokens,
        base_model=base_model,
        freeze_base=freeze_base,
        **kwargs,
    )

    if device is not None:
        model = model.to(device)

    return model
