from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Iterable, Union
import torch
import torch.nn as nn


@torch.no_grad()
def _gate_rows_for_units(H: int, keep_idx: torch.Tensor) -> torch.Tensor:
    idx = keep_idx.to(dtype=torch.long)
    return torch.cat([idx, idx + H, idx + 2 * H], dim=0)

def _rowwise_abs_wg(W: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    return (W * G).abs().sum(dim=1)

@torch.no_grad()
def compute_snip_unit_scores_gru(
    model_with_gru: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    *,
    exit_id: int = -1,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    log_prefix: str = "[SNIP-GRU] ",
) -> torch.Tensor:
    assert hasattr(model_with_gru, "gru") and isinstance(model_with_gru.gru, nn.GRU), \
        "Expected model.gru = nn.GRU"

    model = model_with_gru.to(device)
    model.zero_grad(set_to_none=True)
    model.train(False)

    if isinstance(onebatch_or_loader, tuple):
        data_iter = [onebatch_or_loader]
    else:
        data_iter = iter(onebatch_or_loader)

    used = 0
    while used < max(1, num_batches):
        try:
            xb, yb = next(data_iter)
        except StopIteration:
            break
        if xb.size(0) > max_per_batch:
            xb, yb = xb[:max_per_batch], yb[:max_per_batch]
        xb = xb.to(device, non_blocking=True).long()
        yb = yb.to(device, non_blocking=True).long()

        with torch.enable_grad():
            out = model(xb)
            if isinstance(out, (list, tuple)):
                logits = out[exit_id]
            else:
                logits = out
            logits_use = logits[:, :-1, :].contiguous()
            targets    = yb[:, 1:].contiguous()
            B, T, V = logits_use.shape
            loss = loss_fn(logits_use.view(B*T, V), targets.view(B*T))
            loss.backward()
        used += 1

    gru: nn.GRU = model.gru
    H = int(gru.hidden_size)
    L = int(gru.num_layers)

    per_layer_unit = []
    for k in range(L):
        Wih = getattr(gru, f"weight_ih_l{k}", None)
        Whh = getattr(gru, f"weight_hh_l{k}", None)
        Gih = None if (Wih is None or Wih.grad is None) else Wih.grad.detach()
        Ghh = None if (Whh is None or Whh.grad is None) else Whh.grad.detach()
        if Wih is None or Whh is None or Gih is None or Ghh is None:
            continue
        sih = _rowwise_abs_wg(Wih.detach(), Gih)
        shh = _rowwise_abs_wg(Whh.detach(), Ghh)
        rows = (sih + shh).view(3, H)
        unit = rows.sum(dim=0)
        per_layer_unit.append(unit)

    if not per_layer_unit:
        return torch.ones(H, device=device)

    score = torch.stack(per_layer_unit, dim=0).mean(dim=0)
    if log_prefix:
        top = torch.topk(score, k=min(5, H)).indices.tolist()
        bot = torch.topk(-score, k=min(5, H)).indices.tolist()
        print(f"{log_prefix}H={H} L={L}  top={top}  bottom={bot}")
    return score.detach()


def _slice_gate_rows(W: torch.Tensor, keep: torch.Tensor, H: int) -> torch.Tensor:
    rows = _gate_rows_for_units(H, keep.to(W.device))
    return W.index_select(0, rows)

def _slice_gate_bias(b: torch.Tensor, keep: torch.Tensor, H: int) -> torch.Tensor:
    rows = _gate_rows_for_units(H, keep.to(b.device))
    return b.index_select(0, rows)

def _slice_cols(W: torch.Tensor, keep_cols: Optional[torch.Tensor]) -> torch.Tensor:
    if keep_cols is None:
        return W
    return W.index_select(1, keep_cols.to(W.device))

def _find_head_linear(head: nn.Module) -> Optional[nn.Linear]:
    if isinstance(head, nn.Linear):
        return head
    for m in head.modules():
        if isinstance(m, nn.Linear):
            return m
    return None

@torch.no_grad()
def hard_prune_gru_uniform(
    model_with_gru: nn.Module,
    keep_units: List[int],
    *,
    adjust_exit_heads: bool = True,
) -> nn.Module:
    assert hasattr(model_with_gru, "gru") and isinstance(model_with_gru.gru, nn.GRU)
    old = model_with_gru
    gru_old: nn.GRU = old.gru
    H  = int(gru_old.hidden_size)
    L  = int(gru_old.num_layers)
    K  = int(len(keep_units))
    keep = torch.as_tensor(sorted(set(int(i) for i in keep_units if 0 <= int(i) < H)))

    new = type(old)().__class__.__new__(type(old))
    new.__dict__ = {**old.__dict__}

    gru_new = nn.GRU(
        input_size=gru_old.input_size,
        hidden_size=K,
        num_layers=L,
        bias=gru_old.bias,
        batch_first=getattr(gru_old, "batch_first", False),
        dropout=gru_old.dropout,
        bidirectional=False,
    ).to(next(old.parameters()).device, dtype=next(old.parameters()).dtype)

    prev_keep_cols = None
    for k in range(L):
        Wih_old: torch.Tensor = getattr(gru_old, f"weight_ih_l{k}")
        Whh_old: torch.Tensor = getattr(gru_old, f"weight_hh_l{k}")
        bih_old: torch.Tensor = getattr(gru_old, f"bias_ih_l{k}") if gru_old.bias else None
        bhh_old: torch.Tensor = getattr(gru_old, f"bias_hh_l{k}") if gru_old.bias else None

        Wih_new = _slice_gate_rows(Wih_old, keep, H)
        if k > 0:
            Wih_new = _slice_cols(Wih_new, prev_keep_cols)
        Whh_new = _slice_gate_rows(Whh_old, keep, H)
        Whh_new = _slice_cols(Whh_new, keep)

        getattr(gru_new, f"weight_ih_l{k}").copy_(Wih_new)
        getattr(gru_new, f"weight_hh_l{k}").copy_(Whh_new)

        if gru_old.bias:
            getattr(gru_new, f"bias_ih_l{k}").copy_(_slice_gate_bias(bih_old, keep, H))
            getattr(gru_new, f"bias_hh_l{k}").copy_(_slice_gate_bias(bhh_old, keep, H))

        prev_keep_cols = keep

    new.gru = gru_new

    if adjust_exit_heads and hasattr(new, "exit_heads"):
        for i, head in enumerate(new.exit_heads):
            lin = _find_head_linear(head)
            if lin is None:
                continue
            out_features = lin.out_features
            new_fc = nn.Linear(K, out_features, bias=(lin.bias is not None)).to(
                lin.weight.device, dtype=lin.weight.dtype
            )
            with torch.no_grad():
                k = min(K, lin.in_features)
                new_fc.weight[:, :k].copy_(lin.weight[:, :k])
                if lin.bias is not None:
                    new_fc.bias.copy_(lin.bias)
            if isinstance(head, nn.Linear):
                new.exit_heads[i] = new_fc
            else:
                replaced = False
                for name, m in head.named_modules():
                    if m is lin:
                        try:
                            setattr(head, name, new_fc)
                            replaced = True
                        except Exception:
                            pass
                        break
                if not replaced:
                    new.exit_heads[i] = nn.Sequential(head, new_fc)

    try:
        new.all_state_dict_keys = list(new.state_dict().keys())
        new.trainable_state_dict_keys = [n for n, p in new.named_parameters() if p.requires_grad]
    except Exception:
        pass

    return new


def compute_snip_unit_scores_gru_layers(
    model: nn.Module,
    onebatch_or_loader,
    loss_fn: nn.Module,
    *,
    exit_id: int = -1,
    device: Union[str, torch.device] = "cpu",
    num_batches: int = 1,
    max_per_batch: int = 256,
    log_prefix: str = "[SNIP-GRU-LAYERS] ",
) -> List[torch.Tensor]:
    assert hasattr(model, "gru_layers"), "Expected model.gru_layers (ModuleList)"
    model = model.to(device)
    model.zero_grad(set_to_none=True)
    model.train(False)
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
        xb = xb.to(device).long(); yb = yb.to(device).long()
        with torch.enable_grad():
            out = model(xb)
            logits = out[exit_id] if isinstance(out, (list, tuple)) else out
            if logits.dim() == 3:
                lu = logits[:, :-1, :].contiguous(); tg = yb[:, 1:].contiguous()
                B, T, V = lu.shape
                loss = loss_fn(lu.reshape(B * T, V), tg.reshape(B * T))
            else:
                tgt = yb[:, -1] if yb.dim() == 2 else yb
                loss = loss_fn(logits, tgt)
            loss.backward()
    scores: List[torch.Tensor] = []
    _outg = __import__('os').environ.get("SNOWFL_GRU_SNIP_INROWS_ONLY", "0") != "1"
    _exit_layers = list(getattr(model, "_exit_layers", []) or [])
    _heads = list(getattr(model, "exit_heads", []) or [])
    for _li, gl in enumerate(model.gru_layers):
        H = int(gl.hidden_size)
        Wih, Whh = gl.weight_ih_l0, gl.weight_hh_l0
        if Wih.grad is None or Whh.grad is None:
            scores.append(torch.ones(H, device=Wih.device)); continue
        sih = _rowwise_abs_wg(Wih.detach(), Wih.grad.detach())
        shh = _rowwise_abs_wg(Whh.detach(), Whh.grad.detach())
        s = (sih + shh).view(3, H).sum(dim=0)
        if _outg:
            def _colwise(W):
                return (W.detach().abs() * W.grad.detach().abs()).sum(dim=0)
            s = s + _colwise(Whh)
            if _li + 1 < len(model.gru_layers):
                _nx = model.gru_layers[_li + 1].weight_ih_l0
                if _nx.grad is not None and _nx.shape[1] == H:
                    s = s + _colwise(_nx)
            for _hi, _hl in enumerate(_exit_layers):
                if int(_hl) == _li and _hi < len(_heads):
                    _fc = getattr(_heads[_hi], "fc", None)
                    if _fc is not None and getattr(_fc.weight, "grad", None) is not None \
                       and _fc.weight.shape[1] == H:
                        s = s + _colwise(_fc.weight)
        scores.append(s)
    model.zero_grad(set_to_none=True)
    if log_prefix:
        print(f"{log_prefix}layers={len(scores)} H={[int(s.numel()) for s in scores]}")
    return scores


def create_gru_layer_unit_masks(
    scores_per_layer: List[torch.Tensor],
    keep_ratio: float,
    *,
    min_keep: int = 1,
) -> List[torch.Tensor]:
    masks: List[torch.Tensor] = []
    for s in scores_per_layer:
        H = int(s.numel())
        K = max(int(min_keep), int(round(float(keep_ratio) * H)))
        K = min(K, H)
        keep = torch.topk(s, K).indices
        masks.append(torch.sort(keep).values.cpu())
    return masks


def build_nested_gru_unit_masks(
    scores_per_layer: List[torch.Tensor],
    exits: List[tuple],
    *,
    min_keep: int = 1,
) -> dict:
    order = sorted(exits, key=lambda t: float(t[1]))
    base_keep: dict = {}
    order_cache: dict = {}
    out: dict = {}
    n_layers = len(scores_per_layer)
    for exit_i, width, layer_to in order:
        m: dict = {}
        for k in range(min(int(layer_to) + 1, n_layers)):
            H = int(scores_per_layer[k].numel())
            K = max(int(min_keep), min(H, int(round(float(width) * H))))
            prev = base_keep.get(k, [])
            if len(prev) >= K:
                if k not in order_cache:
                    order_cache[k] = [int(i) for i in
                                      torch.argsort(scores_per_layer[k], descending=True).tolist()]
                _prev_set = set(int(i) for i in prev)
                kept = sorted([idx for idx in order_cache[k] if idx in _prev_set][:K])
            else:
                chosen = set(int(i) for i in prev)
                if k not in order_cache:
                    order_cache[k] = [int(i) for i in
                                      torch.argsort(scores_per_layer[k], descending=True).tolist()]
                for idx in order_cache[k]:
                    if len(chosen) >= K:
                        break
                    chosen.add(idx)
                kept = sorted(chosen)
            base_keep[k] = kept
            m[f"gru_layers.{k}"] = kept
        out[int(exit_i)] = m
    return out


def hard_prune_gru_layers(
    model: nn.Module,
    keep_per_layer: List[torch.Tensor],
    *,
    adjust_exit_heads: bool = True,
) -> nn.Module:
    import copy
    new = copy.deepcopy(model)
    dev = next(model.parameters()).device
    embed_dim = int(model.embedding.embedding_dim)

    new_gru = nn.ModuleList()
    prev_keep: Optional[torch.Tensor] = None
    for k, gl in enumerate(model.gru_layers):
        H = int(gl.hidden_size)
        keep = keep_per_layer[k].to(torch.long)
        K = int(keep.numel())
        in_size = embed_dim if k == 0 else int(prev_keep.numel())
        g = nn.GRU(input_size=in_size, hidden_size=K, num_layers=1,
                   bias=gl.bias, batch_first=getattr(gl, "batch_first", True)).to(dev)
        rows = _gate_rows_for_units(H, keep)
        with torch.no_grad():
            Wih_new = gl.weight_ih_l0.detach().index_select(0, rows.to(dev))
            if k > 0:
                Wih_new = Wih_new.index_select(1, prev_keep.to(dev))
            Whh_new = gl.weight_hh_l0.detach().index_select(0, rows.to(dev)).index_select(1, keep.to(dev))
            g.weight_ih_l0.copy_(Wih_new)
            g.weight_hh_l0.copy_(Whh_new)
            if gl.bias:
                g.bias_ih_l0.copy_(gl.bias_ih_l0.detach().index_select(0, rows.to(dev)))
                g.bias_hh_l0.copy_(gl.bias_hh_l0.detach().index_select(0, rows.to(dev)))
        new_gru.append(g)
        prev_keep = keep
    new.gru_layers = new_gru

    if adjust_exit_heads and hasattr(model, "exit_heads"):
        new_heads = nn.ModuleList()
        for hp, li in zip(model.exit_heads, model._exit_layers):
            keep = keep_per_layer[li].to(torch.long)
            K = int(keep.numel())
            vocab = int(hp.fc.out_features)
            _use_ln = isinstance(getattr(hp, "norm", None), nn.LayerNorm)
            head = type(hp)(K, vocab, dropout=0.0, use_ln=_use_ln,
                            last_token_only=getattr(hp, "last_token_only", True)).to(dev)
            with torch.no_grad():
                head.fc.weight.copy_(hp.fc.weight.detach().index_select(1, keep.to(dev)))
                if hp.fc.bias is not None:
                    head.fc.bias.copy_(hp.fc.bias.detach())
                if _use_ln:
                    head.norm.weight.copy_(
                        hp.norm.weight.detach().index_select(0, keep.to(dev)))
                    head.norm.bias.copy_(
                        hp.norm.bias.detach().index_select(0, keep.to(dev)))
            new_heads.append(head)
        new.exit_heads = new_heads

    _tm = getattr(new, "tier_mod", None)
    if _tm is not None:
        _exit_layers = list(getattr(model, "_exit_layers", []))
        with torch.no_grad():
            for g in range(len(_tm)):
                tmg = _tm[g]
                for k in range(len(tmg.ls)):
                    keep = keep_per_layer[k].to(torch.long).to(dev)
                    tmg.ls[k] = nn.Parameter(tmg.ls[k].detach().index_select(0, keep))
                    tmg.lb[k] = nn.Parameter(tmg.lb[k].detach().index_select(0, keep))
                for h in range(len(tmg.es)):
                    li = int(_exit_layers[h]) if h < len(_exit_layers) else (len(keep_per_layer) - 1)
                    keep = keep_per_layer[li].to(torch.long).to(dev)
                    tmg.es[h] = nn.Parameter(tmg.es[h].detach().index_select(0, keep))
                    tmg.eb[h] = nn.Parameter(tmg.eb[h].detach().index_select(0, keep))

    new.hidden_dim = int(keep_per_layer[-1].numel())
    new._pruned_keep_per_layer = [k.tolist() for k in keep_per_layer]

    _before, _after = set(model.state_dict().keys()), set(new.state_dict().keys())
    if _before != _after:
        raise RuntimeError(
            f"[GRU-PRUNE] keyset changed: missing={sorted(_before - _after)[:6]} "
            f"added={sorted(_after - _before)[:6]} -> the pruned tier would desync from "
            f"the server keyset. Refusing to return a mis-built model."
        )
    return new
