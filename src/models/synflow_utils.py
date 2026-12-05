from __future__ import annotations
from typing import Dict, Tuple, Union, Optional
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


def compute_synflow_channel_scores(
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
    num_iters: int = 1,
    input_size: Optional[Tuple[int, ...]] = None,
    log_prefix: str = "[SynFlow] ",
    exit_index: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    model = model.to(device)

    if input_size is None:
        first_conv = None
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                break
        if first_conv is None:
            raise ValueError("No Conv2d found in model; cannot infer input shape")
        in_ch = first_conv.in_channels
        input_size = (1, in_ch, 32, 32)

    scores: Dict[str, torch.Tensor] = {}

    for iteration in range(max(1, num_iters)):
        model.eval()
        model.zero_grad(set_to_none=True)

        signs = {}
        for name, p in model.named_parameters():
            signs[name] = torch.sign(p.data).clone()
            p.data.abs_()

        x = torch.ones(input_size, device=device, requires_grad=False)
        with torch.enable_grad():
            for p in model.parameters():
                p.requires_grad_(True)

            out = model(x)
            if isinstance(out, (list, tuple)):
                n_exits = len(out)
                if exit_index is not None and 0 <= exit_index < n_exits:
                    out = out[exit_index]
                else:
                    out = out[-1]
            R = out.sum()
            R.backward()

        for name, layer in model.named_modules():
            if isinstance(layer, nn.Conv2d) and layer.weight.grad is not None:
                W = layer.weight.detach()
                G = layer.weight.grad.detach()
                sc = (W * G).abs().sum(dim=(1, 2, 3))
                if name in scores:
                    scores[name] = scores[name] + sc.cpu()
                else:
                    scores[name] = sc.cpu()

        for name, p in model.named_parameters():
            if name in signs:
                p.data.mul_(signs[name].to(p.device))

    if log_prefix:
        n_layers = len(scores)
        total_ch = sum(s.numel() for s in scores.values())
        logger.info(
            f"{log_prefix}iters={num_iters}, scored_layers={n_layers}, "
            f"total_channels={total_ch}"
        )

    model.zero_grad(set_to_none=True)
    return scores


def compute_synflow_unit_scores_gru(
    model_with_gru: nn.Module,
    device: Union[str, torch.device] = "cpu",
    num_iters: int = 1,
    seq_len: int = 80,
    vocab_size: int = 100,
    log_prefix: str = "[SynFlow-GRU] ",
) -> torch.Tensor:
    assert hasattr(model_with_gru, "gru") and isinstance(
        model_with_gru.gru, nn.GRU
    ), "Expected model.gru = nn.GRU"

    model = model_with_gru.to(device)
    gru: nn.GRU = model.gru
    H = int(gru.hidden_size)

    scores = torch.zeros(H)

    for iteration in range(max(1, num_iters)):
        model.eval()
        model.zero_grad(set_to_none=True)

        signs = {}
        for name, p in model.named_parameters():
            signs[name] = torch.sign(p.data).clone()
            p.data.abs_()

        x = torch.ones(1, seq_len, dtype=torch.long, device=device)

        with torch.enable_grad():
            for p in model.parameters():
                p.requires_grad_(True)
            out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            R = out.sum()
            R.backward()

        for layer_k in range(gru.num_layers):
            for suffix in ["ih", "hh"]:
                wname = f"weight_{suffix}_l{layer_k}"
                W = getattr(gru, wname, None)
                if W is None or W.grad is None:
                    continue
                wg = (W.data * W.grad).abs()
                row_scores = wg.sum(dim=1).cpu()
                for gate_offset in [0, H, 2 * H]:
                    scores += row_scores[gate_offset : gate_offset + H]

        for name, p in model.named_parameters():
            if name in signs:
                p.data.mul_(signs[name].to(p.device))

    if log_prefix:
        logger.info(
            f"{log_prefix}iters={num_iters}, hidden_size={H}, "
            f"score_range=[{scores.min():.4e}, {scores.max():.4e}]"
        )

    model.zero_grad(set_to_none=True)
    return scores
