from __future__ import annotations

import ast
import copy
import math
import traceback
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AttrDict
from src.utils import get_func_from_config
from src.apps.clients import epochs_to_batches, ree_early_exit_test
from src.data import cycle
from src.models.model_utils import disable_bn_tracking

from src.apps.clients.reefl_classification_client import (
    ReeFLClassificationClient,
    enforce_black_box_constraints,
)


_DEFAULT_PS = [0.125, 0.25, 0.5, 1.0]


def _coerce_float_list(val, default):
    if isinstance(val, (list, tuple)):
        try:
            return [float(x) for x in val]
        except Exception:
            return list(default)
    if isinstance(val, str):
        s = val.strip()
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except Exception:
            pass
    return list(default)


def _coerce_bool(val, default=True):
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "y", "on")
    return default


class FjORDClassificationClient(ReeFLClassificationClient):
    def __init__(self, cid: str, lid: int, width_scale: float, ckp: AttrDict,
                 *args, **kwargs):
        self._fjord_tier_lid = int(lid)

        kwargs.pop("snip_mask", None)

        try:
            ws = ckp.config.app.args.width_scaling
            deepest_lid = len(list(ws)) - 1
        except Exception:
            deepest_lid = int(lid)
        deepest_lid = max(deepest_lid, int(lid))

        try:
            self.max_p = float(ckp.config.app.args.width_scaling[int(lid)])
        except Exception:
            self.max_p = float(width_scale) if width_scale else 1.0

        try:
            ws_vals = sorted({float(w) for w in ckp.config.app.args.width_scaling})
            self.p_s = ws_vals if ws_vals else list(_DEFAULT_PS)
        except Exception:
            self.p_s = list(_DEFAULT_PS)

        try:
            self.know_distill = _coerce_bool(
                getattr(ckp.config.app.args, "know_distill", True), True)
        except Exception:
            self.know_distill = True

        try:
            self.fjord_fixed_p = _coerce_bool(
                getattr(ckp.config.app.args, "fjord_fixed_p", False), False)
        except Exception:
            self.fjord_fixed_p = False

        kwargs["kl_loss"] = ""
        super().__init__(cid, deepest_lid, 1.0, ckp, *args, **kwargs)

        self.train_all_exits = False
        try:
            setattr(self.net, "last_exit_only", True)
        except Exception:
            pass

        self._od_p: float = float(self.max_p)

        try:
            self._od_rng = np.random.RandomState(abs(hash(("fjord", str(cid)))) % (2**31))
        except Exception:
            self._od_rng = np.random.RandomState(1234)

        self._od_attn_linear_ids = set()
        self._patch_vit_attention_od(self.net)

        self._gru_od_enabled = False
        try:
            self._gru_od_enabled = self._init_gru_structural_od(self.net)
        except Exception as e:
            print(f"[FjORD client {self.cid}] GRU structural OD init failed "
                  f"({e}); falling back to activation _rnn_hook.")
            self._gru_od_enabled = False

        self._od_handles = []
        self._register_od_hooks(self.net)

        print(f"[FjORD client {self.cid}] tier_lid={self._fjord_tier_lid} "
              f"max_p={self.max_p:.3f} p_s={self.p_s} know_distill={self.know_distill} "
              f"gru_structural_od={self._gru_od_enabled} "
              f"(full-depth single-head OD model built)")

    def _discover_classifier(self, net: nn.Module):
        excluded = set()
        out_dims = []

        def _final_linear(mod: nn.Module):
            last = None
            for sub in mod.modules():
                if isinstance(sub, nn.Linear):
                    last = sub
            return last

        heads = getattr(net, "exit_heads", None)
        if isinstance(heads, (nn.ModuleList, list, tuple)):
            for head in heads:
                if isinstance(head, nn.Module):
                    fl = _final_linear(head)
                    if fl is not None:
                        excluded.add(id(fl))
                        out_dims.append(int(fl.out_features))
        h = getattr(net, "head", None)
        if isinstance(h, nn.Linear):
            excluded.add(id(h))
            out_dims.append(int(h.out_features))

        num_classes = None
        for attr in ("num_classes", "vocab_size"):
            v = getattr(net, attr, None)
            if isinstance(v, int) and v > 0:
                num_classes = int(v)
                break
        if num_classes is None and out_dims:
            num_classes = max(set(out_dims), key=out_dims.count)
        return excluded, num_classes

    def _patch_vit_attention_od(self, net: nn.Module):
        import types

        client = self

        eval_keeps_heads = True
        full_head_dim_cfg = None
        try:
            _net_args = self.ckp.config.models.net.args
            _cls = str(getattr(self.ckp.config.models.net, "class", ""))
            if "snowfl_vit" in _cls or getattr(_net_args, "full_head_dim", None) is not None:
                eval_keeps_heads = False
                full_head_dim_cfg = int(getattr(_net_args, "full_head_dim", 64))
        except Exception:
            pass
        self._od_vit_eval_keeps_heads = eval_keeps_heads

        def _is_vit_attention(m: nn.Module) -> bool:
            return (
                isinstance(getattr(m, "q", None), nn.Linear)
                and isinstance(getattr(m, "k", None), nn.Linear)
                and isinstance(getattr(m, "v", None), nn.Linear)
                and isinstance(getattr(m, "proj", None), nn.Linear)
                and isinstance(getattr(m, "num_heads", None), int)
                and getattr(m, "attn_dim", None) is not None
                and getattr(m, "scale", None) is not None
            )

        def _make_od_forward(attn: nn.Module):
            orig_forward = attn.forward
            full_dim = int(attn.attn_dim)
            full_heads = int(attn.num_heads)
            full_head_dim = full_dim // full_heads

            def od_forward(self_attn, x):
                p = float(client._od_p)
                if p >= 1.0 - 1e-6:
                    return orig_forward(x)

                if getattr(self_attn, "attn_adapter_name", None) is not None:
                    return orig_forward(x)

                B, N, C = x.shape
                if eval_keeps_heads:
                    residual_dim_p = max(full_heads, int(full_dim * p))
                    attn_dim_p = residual_dim_p if residual_dim_p % full_heads == 0 else \
                        int(math.ceil(residual_dim_p / full_heads)) * full_heads
                    attn_dim_p = min(attn_dim_p, full_dim)
                    heads_p = full_heads
                    head_dim_p = attn_dim_p // full_heads
                else:
                    heads_p = max(1, int(round(p * full_heads)))
                    heads_p = min(heads_p, full_heads)
                    head_dim_p = full_head_dim
                    attn_dim_p = heads_p * head_dim_p
                    residual_dim_p = attn_dim_p
                residual_dim_p = min(residual_dim_p, full_dim)
                scale_p = head_dim_p ** -0.5

                q = self_attn.q(x)[..., :attn_dim_p]
                k = self_attn.k(x)[..., :attn_dim_p]
                v = self_attn.v(x)[..., :attn_dim_p]
                q = q.reshape(B, N, heads_p, head_dim_p).permute(0, 2, 1, 3)
                k = k.reshape(B, N, heads_p, head_dim_p).permute(0, 2, 1, 3)
                v = v.reshape(B, N, heads_p, head_dim_p).permute(0, 2, 1, 3)

                a = (q @ k.transpose(-2, -1)) * scale_p
                a = a.softmax(dim=-1)
                a = self_attn.attn_drop(a)
                out = (a @ v).transpose(1, 2).reshape(B, N, attn_dim_p)

                if attn_dim_p < full_dim:
                    pad = out.new_zeros(B, N, full_dim - attn_dim_p)
                    out = torch.cat((out, pad), dim=-1)
                out = self_attn.proj(out)
                out = self_attn.proj_drop(out)
                if residual_dim_p < out.shape[-1]:
                    mask = out.new_zeros((1,) * (out.dim() - 1) + (out.shape[-1],))
                    mask[..., :residual_dim_p] = 1.0
                    out = out * mask
                return out

            return types.MethodType(od_forward, attn)

        n_patched = 0
        for _, module in net.named_modules():
            if _is_vit_attention(module):
                for sub in (module.q, module.k, module.v, module.proj):
                    self._od_attn_linear_ids.add(id(sub))
                module.forward = _make_od_forward(module)
                n_patched += 1

        if n_patched > 0:
            print(f"[FjORD client {self.cid}] ViT head-aligned OD: patched "
                  f"{n_patched} Attention block(s) (q/k/v/proj reshaped to eval's "
                  f"6-head x head_dim_p geometry per batch; MLP keeps flat-prefix OD)")

    def _init_gru_structural_od(self, net: nn.Module) -> bool:
        gru_layers = getattr(net, "gru_layers", None)
        if not isinstance(gru_layers, (nn.ModuleList, list, tuple)) or len(gru_layers) == 0:
            return False
        if not all(isinstance(g, nn.GRU) for g in gru_layers):
            return False
        for g in gru_layers:
            if int(getattr(g, "num_layers", 1)) != 1 or bool(getattr(g, "bidirectional", False)):
                return False
            if not bool(getattr(g, "bias", True)):
                return False
        exit_layers = getattr(net, "_exit_layers", None)
        exit_heads = getattr(net, "exit_heads", None)
        if exit_layers is None or exit_heads is None:
            return False

        self._gru_full_H = [int(g.hidden_size) for g in gru_layers]
        self._gru_exit_layers = list(exit_layers)
        try:
            lines = []
            for p in sorted(set(self.p_s) | {float(self.max_p)}):
                Hps = [max(1, int(round(float(p) * H))) for H in self._gru_full_H]
                lines.append(f"p={float(p):.2f}->Hp={Hps}")
            print(f"[FjORD client {self.cid}] GRU structural-narrow OD: "
                  f"full_H={self._gru_full_H} exit_layers={self._gru_exit_layers} "
                  f"| Hp per p = {{{', '.join(lines)}}}")
        except Exception:
            pass
        return True

    def _gru_narrow_forward(self, x: torch.Tensor, p: float):
        net = self.net
        if x.dim() == 3 and x.size(1) == 1 and x.dtype.is_floating_point:
            x = x.squeeze(1).long()
        emb = net.embedding(x)
        h_prev = emb
        head_ptr = 0
        outs = []
        exit_layers = self._gru_exit_layers
        for li, gl in enumerate(net.gru_layers):
            H = int(gl.hidden_size)
            Hp = max(1, int(round(float(p) * H)))
            Hp = min(Hp, H)
            keep = torch.arange(Hp, device=gl.weight_ih_l0.device, dtype=torch.long)
            rows = torch.cat([keep, keep + H, keep + 2 * H], dim=0)
            Wih = gl.weight_ih_l0.index_select(0, rows)
            if li > 0:
                prev_Hp = int(h_prev.shape[-1])
                Wih = Wih[:, :prev_Hp]
            Whh = gl.weight_hh_l0.index_select(0, rows)[:, :Hp]
            bih = gl.bias_ih_l0.index_select(0, rows)
            bhh = gl.bias_hh_l0.index_select(0, rows)

            y = self._gru_cell_seq(h_prev, Wih, Whh, bih, bhh, Hp)

            while head_ptr < len(exit_layers) and exit_layers[head_ptr] == li:
                head = net.exit_heads[head_ptr]
                Wfc = head.fc.weight[:, :Hp]
                bfc = head.fc.bias
                B, T, _ = y.shape
                logits = F.linear(y.reshape(B * T, Hp), Wfc, bfc).reshape(B, T, -1)
                outs.append(logits)
                head_ptr += 1
            h_prev = y

        if getattr(net, "active_exit", None) is not None and outs:
            return outs[int(net.active_exit)]
        if getattr(net, "last_exit_only", False) and outs:
            return outs[-1]
        return outs if outs else h_prev

    @staticmethod
    def _gru_cell_seq(x: torch.Tensor, Wih: torch.Tensor, Whh: torch.Tensor,
                      bih: torch.Tensor, bhh: torch.Tensor, Hp: int) -> torch.Tensor:
        B, T, _ = x.shape
        h = x.new_zeros(B, Hp)
        Wir, Wiz, Win = Wih[:Hp], Wih[Hp:2 * Hp], Wih[2 * Hp:3 * Hp]
        Whr, Whz, Whn = Whh[:Hp], Whh[Hp:2 * Hp], Whh[2 * Hp:3 * Hp]
        bir, biz, bin_ = bih[:Hp], bih[Hp:2 * Hp], bih[2 * Hp:3 * Hp]
        bhr, bhz, bhn = bhh[:Hp], bhh[Hp:2 * Hp], bhh[2 * Hp:3 * Hp]
        ys = []
        for t in range(T):
            xt = x[:, t, :]
            r = torch.sigmoid(F.linear(xt, Wir, bir) + F.linear(h, Whr, bhr))
            z = torch.sigmoid(F.linear(xt, Wiz, biz) + F.linear(h, Whz, bhz))
            n = torch.tanh(F.linear(xt, Win, bin_) + r * F.linear(h, Whn, bhn))
            h = (1.0 - z) * n + z * h
            ys.append(h)
        return torch.stack(ys, dim=1)

    def _register_od_hooks(self, net: nn.Module):
        excluded_ids, num_classes = self._discover_classifier(net)
        self._od_num_classes = num_classes

        def _scale_last_dim(t: torch.Tensor, scale: bool = True):
            p = float(self._od_p)
            if p >= 1.0 - 1e-6:
                return t
            if not torch.is_tensor(t) or t.dim() < 1:
                return t
            K = t.shape[-1]
            if num_classes is not None and K == num_classes:
                return t
            keep = max(1, int(math.ceil(p * K)))
            if keep >= K:
                return t
            mask = t.new_zeros((1,) * (t.dim() - 1) + (K,))
            mask[..., :keep] = 1.0
            return t * mask

        def _conv_hook(module, inputs, output):
            p = float(self._od_p)
            if p >= 1.0 - 1e-6:
                return output
            if not torch.is_tensor(output):
                return output
            K = output.shape[1]
            keep = max(1, int(math.ceil(p * K)))
            if keep >= K:
                return output
            mask = output.new_zeros((1, K) + (1,) * (output.dim() - 2))
            mask[:, :keep] = 1.0
            return output * mask

        def _bn_hook(module, inputs, output):
            p = float(self._od_p)
            if p >= 1.0 - 1e-6:
                return output
            if not torch.is_tensor(output) or output.dim() < 2:
                return output
            K = output.shape[1]
            keep = max(1, int(math.ceil(p * K)))
            if keep >= K:
                return output
            mask = output.new_zeros((1, K) + (1,) * (output.dim() - 2))
            mask[:, :keep] = 1.0
            return output * mask

        def _linear_hook(module, inputs, output):
            return _scale_last_dim(output)

        def _rnn_hook(module, inputs, output):
            if not isinstance(output, tuple) or len(output) < 2:
                return output
            out = _scale_last_dim(output[0], scale=False)
            hidden = output[1]
            if isinstance(hidden, tuple):
                hidden = tuple(_scale_last_dim(h, scale=False) for h in hidden)
            else:
                hidden = _scale_last_dim(hidden, scale=False)
            return (out, hidden) + tuple(output[2:])

        n_conv = n_lin = n_rnn = n_bn = 0
        for _, module in net.named_modules():
            if isinstance(module, nn.Conv2d):
                self._od_handles.append(module.register_forward_hook(_conv_hook))
                n_conv += 1
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                self._od_handles.append(module.register_forward_hook(_bn_hook))
                n_bn += 1
            elif isinstance(module, nn.Linear):
                if id(module) in excluded_ids:
                    continue
                if id(module) in getattr(self, "_od_attn_linear_ids", set()):
                    continue
                if num_classes is not None and int(module.out_features) == num_classes:
                    continue
                self._od_handles.append(module.register_forward_hook(_linear_hook))
                n_lin += 1
            elif isinstance(module, (nn.GRU, nn.LSTM)):
                if getattr(self, "_gru_od_enabled", False):
                    continue
                if num_classes is not None and int(module.hidden_size) == num_classes:
                    continue
                self._od_handles.append(module.register_forward_hook(_rnn_hook))
                n_rnn += 1
        print(f"[FjORD client {self.cid}] registered OD hooks on "
              f"{n_conv} conv + {n_bn} bn + {n_lin} linear + {n_rnn} rnn layers "
              f"(num_classes={num_classes}, excluded {len(excluded_ids)} classifier head(s))")

    def _sample_p(self) -> float:
        if getattr(self, "fjord_fixed_p", False):
            return float(self.max_p)
        cands = [p for p in self.p_s if p <= self.max_p + 1e-9]
        if not cands:
            return float(self.max_p)
        return float(self._od_rng.choice(cands))

    def _fjord_train(self, trainloader, optimizer, finetune_batch, device):
        if finetune_batch == 0:
            return 0.0

        self.net.train()
        self.net.to(device)
        ce = nn.CrossEntropyLoss()

        def _last_logits(out):
            if isinstance(out, (list, tuple)):
                out = out[-1]
            if torch.is_tensor(out) and out.dim() == 3:
                out = out[:, -1, :]
            return out

        avg_loss, total = 0.0, 0
        it = iter(cycle(trainloader))
        for step in range(int(finetune_batch)):
            images, labels = next(it)
            images, labels = images.to(device), labels.to(device)
            if images.dim() == 4 and images.size(1) == 1:
                images = images.expand(-1, 3, images.shape[2], images.shape[3])

            optimizer.zero_grad(set_to_none=True)

            def _od_forward(width: float):
                if getattr(self, "_gru_od_enabled", False) and float(width) < 1.0 - 1e-6:
                    try:
                        return self._gru_narrow_forward(images, float(width))
                    except Exception as _e:
                        if step == 0:
                            print(f"[FjORD client {self.cid}] GRU narrow forward "
                                  f"failed ({_e}); falling back to self.net().")
                        self._od_p = float(width)
                        return self.net(images)
                self._od_p = float(width)
                return self.net(images)

            self._od_p = float(self.max_p)
            t_out = _od_forward(self.max_p)
            teacher_logits = t_out[-1] if isinstance(t_out, (list, tuple)) else t_out

            _seq = (teacher_logits.dim() == 3)

            def _ce_loss(lg):
                if _seq:
                    Vv = lg.shape[-1]
                    return ce(lg[:, :-1, :].reshape(-1, Vv), labels[:, 1:].reshape(-1))
                return ce(lg, labels)

            loss_teacher = _ce_loss(teacher_logits)
            loss_teacher.backward()

            if _seq:
                soft_target = teacher_logits[:, :-1, :].detach().softmax(dim=-1)
            else:
                soft_target = teacher_logits.detach().softmax(dim=1)

            p = self._sample_p()
            self._od_p = float(p)
            s_out = _od_forward(p)
            student_logits = s_out[-1] if isinstance(s_out, (list, tuple)) else s_out

            if self.know_distill:
                if _seq:
                    log_p_student = F.log_softmax(student_logits[:, :-1, :], dim=-1)
                    loss_student = -(soft_target * log_p_student).sum(dim=-1).mean()
                else:
                    log_p_student = F.log_softmax(student_logits, dim=1)
                    loss_student = -(soft_target * log_p_student).sum(dim=1).mean()
            else:
                loss_student = _ce_loss(student_logits)
            loss_student.backward()

            if self.clip:
                torch.nn.utils.clip_grad_value_(self.net.parameters(), self.clip)
            optimizer.step()

            batch_loss = float(loss_teacher.detach().cpu()) + float(loss_student.detach().cpu())
            avg_loss += batch_loss
            total += images.size(0)

            if step == 0:
                print(f"[FjORD client {self.cid}] step0 teacher_p={self.max_p:.3f} "
                      f"student_p={p:.3f} kd={self.know_distill} "
                      f"loss_t={float(loss_teacher):.4f} loss_s={float(loss_student):.4f}")

        self._od_p = float(self.max_p)
        return avg_loss / max(total, 1)

    def _is_gru_model(self) -> bool:
        return hasattr(self.net, "gru_layers") and isinstance(
            getattr(self.net, "gru_layers", None), (nn.ModuleList, list, tuple)
        )

    def _build_fjord_payload(self, sd: dict) -> List[np.ndarray]:
        keys = [k for k in self._payload_keys if k in sd]

        p = float(self.max_p)
        return [sd[k].detach().cpu().numpy() for k in keys]

        from src.models.gru_prune_utils import _gate_rows_for_units

        out: List[np.ndarray] = []
        for k in keys:
            t = sd[k]
            arr = t.detach().cpu()
            if k.startswith("gru_layers.") and (
                k.endswith(".weight_ih_l0") or k.endswith(".weight_hh_l0")
            ):
                O = int(arr.shape[0])
                if O % 3 != 0:
                    out.append(arr.numpy()); continue
                H = O // 3
                Hp = max(1, int(math.ceil(p * H)))
                keep = torch.arange(Hp, dtype=torch.long)
                rows = _gate_rows_for_units(H, keep)
                sliced = arr.index_select(0, rows)
                if k.endswith(".weight_hh_l0"):
                    sliced = sliced.index_select(1, keep)
                elif k.endswith(".weight_ih_l0"):
                    li = int(k.split(".")[1])
                    if li > 0:
                        sliced = sliced.index_select(1, keep)
                out.append(sliced.numpy())
            elif k.startswith("gru_layers.") and (
                k.endswith(".bias_ih_l0") or k.endswith(".bias_hh_l0")
            ):
                C = int(arr.shape[0])
                if C % 3 != 0:
                    out.append(arr.numpy()); continue
                H = C // 3
                Hp = max(1, int(math.ceil(p * H)))
                keep = torch.arange(Hp, dtype=torch.long)
                rows = _gate_rows_for_units(H, keep)
                out.append(arr.index_select(0, rows).numpy())
            elif k.startswith("exit_heads.") and k.endswith(".fc.weight"):
                Hcol = int(arr.shape[1])
                Hp = max(1, int(math.ceil(p * Hcol)))
                out.append(arr[:, :Hp].numpy())
            else:
                out.append(arr.numpy())
        return out

    def fit(self, parameters, config):
        cfg = dict(config or {})

        if "max_p" in cfg:
            try:
                self.max_p = float(cfg["max_p"])
            except Exception:
                pass
        if "p_s" in cfg:
            self.p_s = _coerce_float_list(cfg["p_s"], self.p_s)
        if "know_distill" in cfg:
            self.know_distill = _coerce_bool(cfg["know_distill"], self.know_distill)
        if "fjord_fixed_p" in cfg:
            self.fjord_fixed_p = _coerce_bool(cfg["fjord_fixed_p"], getattr(self, "fjord_fixed_p", False))

        raw_order = cfg.get("keys_prog", None)
        order = list(raw_order) if isinstance(raw_order, (list, tuple)) else None
        if not order:
            order = list(self.local_full_keys)
            print(f"[FjORD client {self.cid}] fit(): keys_prog missing -> FULL "
                  f"payload ({len(order)} keys)")
        self._payload_keys = order

        try:
            self.set_parameters(parameters, keys_override=self._payload_keys)
        except Exception as e:
            print(f"[FjORD client {self.cid}] ERROR set_parameters: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self._fjord_tier_lid),
                "train_mode": "fjord_preload_failed",
                "max_p": float(self.max_p),
                "error": "set_parameters_failed",
            }

        round_config = AttrDict(cfg)
        rnd = int(getattr(round_config, "current_round", 0))
        app_args = getattr(getattr(self.ckp, "config", AttrDict()), "app", AttrDict())
        app_args = getattr(app_args, "args", AttrDict())

        for _, p in self.net.named_parameters():
            p.requires_grad = True
        torch.set_grad_enabled(True)
        self.net.train()

        try:
            optim_func = get_func_from_config(self.net_config.optimizer)
            base_lr = float(getattr(round_config, "lr", 0.001))
            opt_args = dict(getattr(self.net_config.optimizer, "args", {}))
            opt_args.pop("lr", None)
            opt_args["lr"] = base_lr
            optimizer = optim_func(
                [p for p in self.net.parameters() if p.requires_grad], **opt_args)
        except Exception as e:
            print(f"[FjORD client {self.cid}] ERROR optimizer: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self._fjord_tier_lid),
                "train_mode": "fjord_optim_failed",
                "max_p": float(self.max_p),
                "error": "optimizer_init_failed",
            }

        try:
            try:
                from src.apps.clients.reefl_classification_client import _safe_num_workers
                num_workers = _safe_num_workers(0)
            except Exception:
                num_workers = 0
            trainloader = self.dataloader(
                data_pool='train', cid=self.cid, partition='train',
                batch_size=int(self.batch_size), num_workers=num_workers,
                shuffle=True, augment=True,
            )
            self.net.to(self.device)
            ds_len = int(len(trainloader.dataset))
            if ds_len == 0:
                return self.get_parameters(), 0, {
                    "fed_train_loss": 0.0,
                    "lid": int(self._fjord_tier_lid),
                    "train_mode": "fjord_empty_partition",
                    "max_p": float(self.max_p),
                }
        except Exception as e:
            print(f"[FjORD client {self.cid}] ERROR dataloader: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self._fjord_tier_lid),
                "train_mode": "fjord_dataloader_failed",
                "max_p": float(self.max_p),
                "error": "dataloader_build_failed",
            }

        total_fb = epochs_to_batches(self.local_epochs, ds_len, self.batch_size)
        if total_fb == 0:
            return self.get_parameters(), ds_len, {
                "fed_train_loss": 0.0,
                "lid": int(self._fjord_tier_lid),
                "train_mode": "fjord_zero_steps",
                "max_p": float(self.max_p),
            }

        print(f"[FjORD client {self.cid}] TRAIN steps={int(total_fb)} lr={base_lr} "
              f"max_p={self.max_p:.3f} kd={self.know_distill}")
        loss = self._fjord_train(trainloader, optimizer, int(total_fb), self.device)

        sd = self.net.state_dict()
        payload = self._build_fjord_payload(sd)
        return payload, ds_len, {
            "fed_train_loss": float(loss),
            "lid": int(self._fjord_tier_lid),
            "train_mode": "fjord_od_kd" if self.know_distill else "fjord_od",
            "max_p": float(self.max_p),
            "width_scale": float(self.max_p),
            "keyset_kind": "full",
            "payload_len": float(len(self._payload_keys)),
        }
