from typing import Optional, Union
import torch
import torch.nn as nn


@torch.enable_grad()
def recalibrate_ln_affine(
    model: nn.Module,
    loader,
    device: Union[str, torch.device] = "cuda",
    num_batches: int = 20,
    lr: float = 5e-3,
    momentum: float = 0.9,
    exit_idx: Optional[int] = None,
    also_head: bool = False,
    log_prefix: str = "",
) -> nn.Module:
    dev = device
    try:
        model.to(dev)
    except Exception:
        pass

    ln_params = [p for m in model.modules()
                 if isinstance(m, nn.LayerNorm) and getattr(m, "elementwise_affine", False)
                 for p in (m.weight, m.bias) if p is not None]

    head_params = []
    if also_head:
        heads = getattr(model, "exit_heads", None)
        if heads is not None and exit_idx is not None and 0 <= int(exit_idx) < len(heads):
            head_params = list(heads[int(exit_idx)].parameters())
        elif hasattr(model, "head") and isinstance(getattr(model, "head"), nn.Module):
            head_params = list(model.head.parameters())

    train_params = [p for p in (ln_params + head_params) if p is not None]
    if not train_params:
        return model.eval()

    saved_req = [(p, bool(p.requires_grad)) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in train_params:
        p.requires_grad_(True)

    opt = torch.optim.SGD(train_params, lr=float(lr), momentum=float(momentum))
    crit = nn.CrossEntropyLoss()
    was_training = bool(model.training)
    model.eval()

    n = 0
    last_loss = float("nan")
    for batch in loader:
        if n >= max(1, int(num_batches)):
            break
        try:
            x, y = batch
        except Exception:
            continue
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        if y.dtype != torch.long:
            y = y.long()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        if isinstance(out, (list, tuple)):
            logits = out[int(exit_idx)] if (exit_idx is not None and 0 <= int(exit_idx) < len(out)) else out[-1]
        else:
            logits = out
        loss = crit(logits, y)
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
        n += 1

    for p, req in saved_req:
        p.requires_grad_(req)

    if log_prefix:
        print(f"{log_prefix}LN-recal: refit {len(ln_params)} LN-affine + {len(head_params)} head "
              f"params on {n} val batches (lr={lr}, last_loss={last_loss:.4f})")
    return model.eval()
