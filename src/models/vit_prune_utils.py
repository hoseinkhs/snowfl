from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


def model_is_vit_blocks(m: nn.Module) -> bool:
    if not hasattr(m, "blocks"):
        return False
    blocks = getattr(m, "blocks")
    try:
        if len(blocks) == 0:
            return False
        b0 = blocks[0]
    except Exception:
        return False
    return (
        hasattr(b0, "attn") and hasattr(b0.attn, "q")
        and hasattr(b0, "mlp") and hasattr(b0.mlp, "fc1")
    )


def _row_score(lin: nn.Linear) -> Optional[torch.Tensor]:
    if lin is None or lin.weight is None or lin.weight.grad is None:
        return None
    W = lin.weight.detach()
    G = lin.weight.grad.detach()
    return (W * G).abs().sum(dim=1)


@torch.no_grad()
def _slice_iter(onebatch_or_loader, num_batches: int, max_per_batch: int):
    if isinstance(onebatch_or_loader, tuple):
        batches = [onebatch_or_loader]
    else:
        batches = []
        it = iter(onebatch_or_loader)
        for _ in range(max(1, num_batches)):
            try:
                batches.append(next(it))
            except StopIteration:
                break
    for xb, yb in batches:
        if xb.size(0) > max_per_batch:
            xb, yb = xb[:max_per_batch], yb[:max_per_batch]
        yield xb, yb


def compute_snip_unit_scores_vit_blocks(
    model: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    *,
    exit_id: int = -1,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    log_prefix: str = "[SNIP-ViT] ",
) -> List[Dict[str, torch.Tensor]]:
    assert model_is_vit_blocks(model), "Expected SNOWFL block-based ViT"
    model = model.to(device)
    model.zero_grad(set_to_none=True)
    model.train(False)

    used = 0
    for xb, yb in _slice_iter(onebatch_or_loader, num_batches, max_per_batch):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if yb.dtype != torch.long:
            yb = yb.long()
        with torch.enable_grad():
            out = model(xb)
            logits = out[exit_id] if isinstance(out, (list, tuple)) else out
            loss = loss_fn(logits, yb)
            loss.backward()
        used += 1

    scores: List[Dict[str, torch.Tensor]] = []
    for blk in model.blocks:
        attn = blk.attn
        mlp = blk.mlp
        d_attn = int(attn.q.out_features)
        h = int(mlp.fc1.out_features)
        sq = _row_score(attn.q)
        sk = _row_score(attn.k)
        sv = _row_score(attn.v)
        if attn.proj.weight.grad is not None:
            Wp = attn.proj.weight.detach()
            Gp = attn.proj.weight.grad.detach()
            sproj_in = (Wp * Gp).abs().sum(dim=0)
        else:
            sproj_in = None
        smlp = _row_score(mlp.fc1)
        scores.append({
            "q": sq if sq is not None else torch.ones(d_attn, device=device),
            "k": sk if sk is not None else torch.ones(d_attn, device=device),
            "v": sv if sv is not None else torch.ones(d_attn, device=device),
            "proj_in": sproj_in if sproj_in is not None else torch.ones(d_attn, device=device),
            "mlp": smlp if smlp is not None else torch.ones(h, device=device),
        })
    model.zero_grad(set_to_none=True)
    if log_prefix:
        print(f"{log_prefix}blocks={len(scores)} batches={used} "
              f"d_attn={int(model.blocks[0].attn.q.out_features)} "
              f"H={int(model.blocks[0].mlp.fc1.out_features)}")
    return scores


def _head_saliency(block_scores: Dict[str, torch.Tensor], head_dim: int) -> torch.Tensor:
    s = (block_scores["q"] + block_scores["k"]
         + block_scores["v"] + block_scores["proj_in"]).float().detach().cpu()
    d_attn = int(s.numel())
    nh = d_attn // int(head_dim)
    return s[: nh * int(head_dim)].view(nh, int(head_dim)).sum(dim=1)


def _expand_heads_to_features(keep_heads: List[int], head_dim: int) -> List[int]:
    out: List[int] = []
    for hidx in sorted(int(h) for h in keep_heads):
        base = hidx * int(head_dim)
        out.extend(range(base, base + int(head_dim)))
    return out


def build_nested_vit_masks(
    scores_per_block: List[Dict[str, torch.Tensor]],
    exits: List[Tuple[int, float, int]],
    *,
    head_dim: int = 64,
    full_num_heads: int = 6,
    min_heads: int = 1,
    min_mlp: int = 1,
) -> Dict[int, Dict[str, List[int]]]:
    order = sorted(exits, key=lambda t: float(t[1]))
    n_blocks = len(scores_per_block)

    base_heads: Dict[int, List[int]] = {}
    base_mlp: Dict[int, List[int]] = {}
    mlp_order_cache: Dict[int, List[int]] = {}
    out: Dict[int, Dict[str, List[int]]] = {}

    for exit_i, width, block_to in order:
        m: Dict[str, List[int]] = {}
        for b in range(min(int(block_to) + 1, n_blocks)):
            bs = scores_per_block[b]
            d_attn = int(bs["q"].numel())
            nh_full = d_attn // int(head_dim)
            K_heads = max(int(min_heads), min(nh_full, int(round(float(width) * nh_full))))
            prev_heads = base_heads.get(b, [])
            head_sal = _head_saliency(bs, head_dim)
            rank = [int(i) for i in torch.argsort(head_sal, descending=True).tolist()]
            if len(prev_heads) >= K_heads:
                _prev_h = set(int(h) for h in prev_heads)
                kept_heads = sorted([h for h in rank if h in _prev_h][:K_heads])
            else:
                chosen = set(int(h) for h in prev_heads)
                for hidx in rank:
                    if len(chosen) >= K_heads:
                        break
                    chosen.add(hidx)
                kept_heads = sorted(chosen)
            base_heads[b] = kept_heads
            m[f"blocks.{b}.attn"] = _expand_heads_to_features(kept_heads, head_dim)

            H = int(bs["mlp"].numel())
            K_mlp = max(int(min_mlp), min(H, int(round(float(width) * H))))
            prev_mlp = base_mlp.get(b, [])
            if b not in mlp_order_cache:
                mlp_order_cache[b] = [int(i) for i in
                                      torch.argsort(bs["mlp"].float().detach().cpu(),
                                                    descending=True).tolist()]
            if len(prev_mlp) >= K_mlp:
                _prev_u = set(int(u) for u in prev_mlp)
                kept_mlp = sorted([u for u in mlp_order_cache[b] if u in _prev_u][:K_mlp])
            else:
                chosen_u = set(int(u) for u in prev_mlp)
                for uidx in mlp_order_cache[b]:
                    if len(chosen_u) >= K_mlp:
                        break
                    chosen_u.add(uidx)
                kept_mlp = sorted(chosen_u)
            base_mlp[b] = kept_mlp
            m[f"blocks.{b}.mlp"] = kept_mlp
        out[int(exit_i)] = m
    return out


def _new_linear_out(lin: nn.Linear, keep_out: List[int], device, dtype) -> nn.Linear:
    idx = torch.as_tensor(sorted(int(i) for i in keep_out), dtype=torch.long, device=lin.weight.device)
    new = nn.Linear(lin.in_features, int(idx.numel()), bias=(lin.bias is not None)).to(device=device, dtype=dtype)
    with torch.no_grad():
        new.weight.copy_(lin.weight.detach().index_select(0, idx).to(device=device, dtype=dtype))
        if lin.bias is not None:
            new.bias.copy_(lin.bias.detach().index_select(0, idx).to(device=device, dtype=dtype))
    return new


def _new_linear_in(lin: nn.Linear, keep_in: List[int], device, dtype) -> nn.Linear:
    idx = torch.as_tensor(sorted(int(i) for i in keep_in), dtype=torch.long, device=lin.weight.device)
    new = nn.Linear(int(idx.numel()), lin.out_features, bias=(lin.bias is not None)).to(device=device, dtype=dtype)
    with torch.no_grad():
        new.weight.copy_(lin.weight.detach().index_select(1, idx).to(device=device, dtype=dtype))
        if lin.bias is not None:
            new.bias.copy_(lin.bias.detach().to(device=device, dtype=dtype))
    return new


@torch.no_grad()
def hard_prune_vit(
    model: nn.Module,
    mask: Dict[str, List[int]],
    *,
    skip_deepcopy: bool = False,
    head_dim: Optional[int] = None,
    **_unused,
) -> nn.Module:
    assert model_is_vit_blocks(model), "hard_prune_vit: not a block-based ViT"
    if not skip_deepcopy:
        model = copy.deepcopy(model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    if head_dim is None:
        a0 = model.blocks[0].attn
        head_dim = int(a0.q.out_features) // int(a0.num_heads)
    head_dim = int(head_dim)

    mask = mask if isinstance(mask, dict) else {}

    for b, blk in enumerate(model.blocks):
        attn = blk.attn
        mlp = blk.mlp

        keep_attn = mask.get(f"blocks.{b}.attn")
        if keep_attn:
            keep_attn = sorted(int(i) for i in keep_attn
                               if 0 <= int(i) < int(attn.q.out_features))
            if keep_attn and len(keep_attn) < int(attn.q.out_features):
                attn.q = _new_linear_out(attn.q, keep_attn, device, dtype)
                attn.k = _new_linear_out(attn.k, keep_attn, device, dtype)
                attn.v = _new_linear_out(attn.v, keep_attn, device, dtype)
                attn.proj = _new_linear_in(attn.proj, keep_attn, device, dtype)
                new_attn_dim = int(attn.q.out_features)
                assert new_attn_dim % head_dim == 0, (
                    f"pruned attn_dim {new_attn_dim} not a multiple of head_dim {head_dim} "
                    f"(attention masks must keep whole heads)"
                )
                attn.attn_dim = new_attn_dim
                attn.num_heads = new_attn_dim // head_dim

        keep_mlp = mask.get(f"blocks.{b}.mlp")
        if keep_mlp:
            keep_mlp = sorted(int(i) for i in keep_mlp
                              if 0 <= int(i) < int(mlp.fc1.out_features))
            if keep_mlp and len(keep_mlp) < int(mlp.fc1.out_features):
                mlp.fc1 = _new_linear_out(mlp.fc1, keep_mlp, device, dtype)
                mlp.fc2 = _new_linear_in(mlp.fc2, keep_mlp, device, dtype)

    try:
        model.all_state_dict_keys = list(model.state_dict().keys())
        model.trainable_state_dict_keys = [
            n for n, p in model.named_parameters() if p.requires_grad
        ]
    except Exception:
        pass
    model._pruned_vit_mask = {k: list(v) for k, v in mask.items()}
    return model
