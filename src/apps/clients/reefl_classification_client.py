import os
import copy
from typing import List, Dict
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import ray

from config import AttrDict
from src.utils import get_func_from_config
from src.apps.clients import ClassificationClient, epochs_to_batches, ree_early_exit_test
from src.data import cycle

from src.models.model_utils import prune, disable_bn_tracking

import hashlib

import ast
from flwr.common import parameters_to_weights

import traceback

def _peek_shapes(arrs, k=4):
    try:
        return [tuple(np.asarray(a).shape) for a in arrs[:k]]
    except Exception:
        return ["<n/a>"]

def _sd_shapes(sd, keys, k=4):
    out = []
    for kk in keys[:k]:
        if kk in sd:
            try:
                out.append((kk, tuple(sd[kk].shape)))
            except Exception:
                out.append((kk, "<n/a>"))
        else:
            out.append((kk, "<missing-in-sd>"))
    return out


def _coerce_list_arg(val):
    if isinstance(val, (list, tuple)):
        return list(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith('['):
            try:
                return list(ast.literal_eval(s))
            except Exception:
                return [int(x) for x in s.strip('[]').split(',') if x]
    return val


def _parse_modes(obj):
    if isinstance(obj, (list, tuple)):
        return [str(x).lower() for x in obj]
    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith("["):
            try:
                vals = ast.literal_eval(s)
                return [str(x).lower() for x in vals]
            except Exception:
                return [s.lower()]
        return [s.lower()]
    return []


def _sig(keys):
    return hashlib.sha1("|".join(keys).encode()).hexdigest()[:10]

def _safe_num_workers(default: int = 0) -> int:
    try:
        n = len(ray.worker.get_resource_ids().get("CPU", []))
        return int(n) if n > 0 else default
    except Exception:
        pass
    try:
        return max(0, min(4, (os.cpu_count() or 2) - 1))
    except Exception:
        return default

def enforce_black_box_constraints(model: torch.nn.Module, trainable_keys, stage: str):
    trainable_keys = set(trainable_keys or [])

    model.train() if stage == "train" else model.eval()

    for name, p in model.named_parameters():
        p.requires_grad = (stage == "train" and name in trainable_keys)

    if stage == "train":
        for _, m in model.named_modules():
            has_param = False
            any_trainable = False
            for _, p in m.named_parameters(recurse=False):
                has_param = True
                if getattr(p, "requires_grad", False):
                    any_trainable = True
                    break
            if has_param and not any_trainable:
                m.eval()


def _compute_kl_loss(kl_criterion, source, target, softmax_temp=1.0):
    kl = kl_criterion(
        F.log_softmax(source / softmax_temp, dim=-1),
        F.log_softmax(target / softmax_temp, dim=-1)
    ) * (softmax_temp ** 2)
    if source.dim() == 3:
        kl = kl / float(source.shape[1])
    return kl


def _difficulty_weighted_kl(student, teacher, softmax_temp=1.0):
    import torch
    s, t = student, teacher
    if s.dim() == 3:
        V = s.shape[-1]
        s = s.reshape(-1, V)
        t = t.reshape(-1, V)
    Tt = float(softmax_temp)
    log_s = F.log_softmax(s / Tt, dim=1)
    p_t = F.softmax(t / Tt, dim=1)
    kl_per = (p_t * (p_t.clamp_min(1e-8).log() - log_s)).sum(dim=1) * (Tt ** 2)
    with torch.no_grad():
        p0 = F.softmax(t, dim=1)
        ent = -(p0 * p0.clamp_min(1e-8).log()).sum(dim=1)
        w = ent / (ent.mean() + 1e-8)
    return (w * kl_per).mean()


def train(
    net,
    max_exit_layer,
    trainloader,
    valloader,
    optimizer,
    finetune_batch,
    device: str,
    round: int,
    kl_ramp_rounds: int = 0,
    exit_weighting: str = 'uniform',
    mu: float = 0,
    kl_loss: str = '',
    kl_weight=None,
    kl_softmax_temp=1.0,
    aggregation='fedavg',
    prev_grads=None,
    global_params=None,
    feddyn_alpha=0.0,
    clip=1,
    *,
    trainable_keys=None,
    inclusivefl: bool = False,
    inclusive_weights=None,
    inclusive_gamma: float = 1.0,
    inclusive_norm: str = "sum",
):
    if finetune_batch == 0:
        return 0.0

    import torch
    import numpy as np
    torch.set_grad_enabled(True)
    net.train()
    enforce_black_box_constraints(net, trainable_keys, stage="train")

    n_tr = sum(1 for _, p in net.named_parameters() if p.requires_grad)
    if n_tr == 0:
        raise RuntimeError("No trainable params selected for this step (empty keyset).")

    criterion = torch.nn.CrossEntropyLoss()
    trainable_keys_set = set(trainable_keys or [])

    kl_mode = str(kl_loss).lower().strip()
    use_kl = kl_mode in ('forward', 'all', 'dynamic', 'dynamic_ma', 'depthfl', 'mutual', 'scalefl', 'scale', 'diffrevkl')
    if use_kl:
        kl_criterion = torch.nn.KLDivLoss(reduction='batchmean', log_target=True)

    T = float(kl_softmax_temp) if kl_softmax_temp is not None else 1.0
    alpha = float(kl_weight) if kl_weight is not None else 1.0

    if use_kl and kl_ramp_rounds and int(kl_ramp_rounds) > 0:
        _R = float(int(kl_ramp_rounds)); _t = min(float(round), _R) / _R
        if kl_mode in ('all', 'depthfl', 'mutual', 'dynamic_ma'):
            _s = float(np.exp(-5.0 * (1.0 - _t) ** 2))
        elif kl_mode in ('forward', 'scalefl', 'scale'):
            _s = 1.0 if _t >= 0.25 else 0.0
        else:
            _s = 1.0
        alpha = alpha * _s

    if aggregation == 'feddyn':
        assert prev_grads is not None and global_params is not None
        for k in list(prev_grads.keys()):
            prev_grads[k] = prev_grads[k].to(device)
        for k in list(global_params.keys()):
            global_params[k] = global_params[k].to(device)

    last_round_model = copy.deepcopy(net) if mu > 0 else None

    if kl_mode in ('dynamic_ma',):
        mode_str = "ReeFL-DynamicMA"
    elif kl_mode in ('dynamic',):
        mode_str = "ReeFL-Dynamic"
    elif kl_mode in ('depthfl', 'all', 'mutual'):
        mode_str = "DepthFL-KD"
    elif kl_mode in ('scalefl', 'scale', 'forward'):
        mode_str = "ScaleFL-KD"
    elif inclusivefl:
        mode_str = "AllExits"
    else:
        mode_str = "LastOnly"

    try:
        some_param = next(net.parameters())
        pdev = str(some_param.device)
    except StopIteration:
        pdev = "<no-params>"

    print(f"[TRAIN start] lid={max_exit_layer} steps={finetune_batch} device={device} "
          f"param_device={pdev} trainables={n_tr} mode={mode_str} kl_weight={alpha}")

    avg_loss, total = 0.0, 0
    train_iter = iter(cycle(trainloader))
    val_iter = iter(cycle(valloader)) if valloader else None

    _deep_stab = os.environ.get('SNOWFL_DEEP_STAB', '0') == '1'
    try:
        _deep_stab_kd = float(os.environ.get('SNOWFL_DEEP_STAB_KD', '0.1'))
    except Exception:
        _deep_stab_kd = 0.1
    _deep_stab_active = _deep_stab and (exit_weighting == 'triangular')
    if _deep_stab_active:
        print(f"[DEEPSTAB ACTIVE] sqrt exit-weight cap + ensemble-mean teacher reg "
              f"(SNOWFL_DEEP_STAB=1, SNOWFL_DEEP_STAB_KD={_deep_stab_kd})")

    _ds_loss_sum = [0.0] * (max_exit_layer + 1)
    _ds_loss_cnt = 0

    if kl_mode == 'dynamic_ma':
        ma_train_loss = np.array([0.0] * (max_exit_layer + 1))

    try:
        for step in range(int(finetune_batch)):
            try:
                images, labels = next(train_iter)
            except Exception as e:
                print(f"[TRAIN ERROR] fetching batch at step={step}: {e}")
                traceback.print_exc()
                raise

            images, labels = images.to(device), labels.to(device)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            else:
                net.zero_grad(set_to_none=True)

            if images.dim() == 4 and images.size(1) == 1:
                images = images.expand(-1, 3, images.shape[2], images.shape[3])

            try:
                outputs = net(images)
            except Exception as e:
                print(f"[TRAIN ERROR] forward at step={step}: {e}")
                print(f"  images.shape={tuple(images.shape)} images.device={images.device} dtype={images.dtype}")
                traceback.print_exc()
                raise

            if torch.is_tensor(outputs):
                outputs = [outputs]

            _seq_lm = (
                len(outputs) > 0 and torch.is_tensor(outputs[0]) and outputs[0].dim() == 3
                and torch.is_tensor(labels) and labels.dim() == 2
            )
            if not _seq_lm:
                norm_outs = []
                for o in outputs:
                    if isinstance(o, torch.Tensor) and o.dim() == 3:
                        norm_outs.append(o[:, -1, :])
                    else:
                        norm_outs.append(o)
                outputs = norm_outs

                if isinstance(labels, torch.Tensor) and labels.dim() > 1:
                    labels = labels[:, -1]

            if step == 0:
                try:
                    oshapes = [tuple(o.shape) for o in outputs]
                except Exception:
                    oshapes = ["<n/a>"]
                print(f"[TRAIN step0] outs={len(outputs)} shapes={oshapes} "
                      f"labels={tuple(labels.shape)}")

            loss = 0.0
            kl_loss_term = 0.0

            for i, output in enumerate(outputs):
                if _seq_lm:
                    _V = output.shape[-1]
                    train_loss_i = criterion(
                        output[:, :-1, :].reshape(-1, _V), labels[:, 1:].reshape(-1))
                else:
                    train_loss_i = criterion(output, labels)

                if mu > 0:
                    proximal_term = 0.0
                    for w, w_t in zip(net.parameters(), last_round_model.parameters()):
                        proximal_term += (w - w_t).norm(2)
                    train_loss_i = train_loss_i + (mu / 2) * proximal_term

                try:
                    _ds_loss_sum[i] += float(train_loss_i.detach().cpu())
                except Exception:
                    pass

                if exit_weighting == 'triangular':
                    _ew = float(i + 1) ** 0.5 if _deep_stab_active else float(i + 1)
                else:
                    _ew = 1.0
                loss = loss + train_loss_i * _ew


                if kl_mode in ('all', 'depthfl', 'mutual'):
                    for j, target_output in enumerate(outputs):
                        if j != i:
                            kl_loss_term = kl_loss_term + _compute_kl_loss(
                                kl_criterion, output, target_output.detach(), softmax_temp=T
                            )

            _ds_loss_cnt += 1

            if use_kl and max_exit_layer > 0 and len(outputs) > 1:
                if kl_mode in ('forward', 'scalefl', 'scale'):
                    teacher = outputs[-1].detach()
                    for j in range(len(outputs) - 1):
                        _kw = float(j + 1) if exit_weighting == 'triangular' else 1.0
                        kl_loss_term = kl_loss_term + _kw * _compute_kl_loss(
                            kl_criterion, outputs[j], teacher, softmax_temp=T
                        )

                elif kl_mode == 'dynamic':
                    with torch.no_grad():
                        if val_iter:
                            v_images, v_labels = next(val_iter)
                        else:
                            v_images, v_labels = next(train_iter)
                        v_images, v_labels = v_images.to(device), v_labels.to(device)
                        if v_images.dim() == 4 and v_images.size(1) == 1:
                            v_images = v_images.expand(-1, 3, v_images.shape[2], v_images.shape[3])

                        val_outputs = net(v_images)
                        if torch.is_tensor(val_outputs):
                            val_outputs = [val_outputs]

                        val_losses = [criterion(vo, v_labels) for vo in val_outputs]
                        min_i = torch.argmin(torch.stack(val_losses)).item()

                    teacher = outputs[min_i].detach()
                    for j in range(len(outputs)):
                        if j != min_i:
                            kl_loss_term = kl_loss_term + _compute_kl_loss(
                                kl_criterion, outputs[j], teacher, softmax_temp=T
                            )

                elif kl_mode == 'dynamic_ma':
                    with torch.no_grad():
                        if val_iter is not None:
                            _vmi, _vml = next(val_iter)
                        else:
                            _vmi, _vml = next(train_iter)
                        _vmi, _vml = _vmi.to(device), _vml.to(device)
                        if _vmi.dim() == 4 and _vmi.size(1) == 1:
                            _vmi = _vmi.expand(-1, 3, _vmi.shape[2], _vmi.shape[3])
                        _vmo = net(_vmi)
                        if torch.is_tensor(_vmo):
                            _vmo = [_vmo]
                        for _k2, _vo2 in enumerate(_vmo):
                            if _k2 < len(ma_train_loss):
                                ma_train_loss[_k2] = 0.8 * ma_train_loss[_k2] + 0.2 * float(criterion(_vo2, _vml).item())
                    min_i = int(np.argmin(ma_train_loss[:len(outputs)]))
                    teacher = outputs[min_i].detach()
                    for j in range(len(outputs)):
                        if j != min_i:
                            kl_loss_term = kl_loss_term + _compute_kl_loss(
                                kl_criterion, outputs[j], teacher, softmax_temp=T
                            )

                elif kl_mode == 'diffrevkl':
                    for j in range(len(outputs) - 1):
                        teacher = outputs[j + 1].detach()
                        kl_loss_term = kl_loss_term + _difficulty_weighted_kl(
                            outputs[j], teacher, softmax_temp=T
                        )

            if use_kl and max_exit_layer > 0:
                if kl_mode in ('all', 'depthfl', 'mutual'):
                    kl_loss_term = kl_loss_term / max(1, max_exit_layer)
                elif kl_mode == 'diffrevkl':
                    kl_loss_term = kl_loss_term / max(1, len(outputs) - 1)

                loss = loss + alpha * kl_loss_term

            if exit_weighting == 'triangular' and len(outputs) > 1:
                _N = len(outputs)
                loss = loss / (float(_N) * (float(_N) + 1.0) / 2.0)

            if _deep_stab_active and use_kl and len(outputs) > 1:
                try:
                    _deep_out = outputs[-1]
                    if not _seq_lm and _deep_out.dim() == 2:
                        _ens_mean = torch.stack(
                            [o.detach() for o in outputs], dim=0
                        ).mean(dim=0)
                        loss = loss + _deep_stab_kd * _compute_kl_loss(
                            kl_criterion, _deep_out, _ens_mean, softmax_temp=T
                        )
                except Exception as _e:
                    print(f"[DEEPSTAB WARN] ensemble-mean teacher reg skipped: {_e}")

            if aggregation == 'feddyn' and trainable_keys_set:
                for k, param in net.named_parameters():
                    if k not in trainable_keys_set:
                        continue
                    if (k not in prev_grads) or (k not in global_params):
                        continue
                    curr_param = param.flatten()
                    assert prev_grads[k].numel() == curr_param.numel()
                    lin_penalty = torch.dot(curr_param, prev_grads[k])
                    quad_penalty = feddyn_alpha / 2.0 * torch.sum((curr_param - global_params[k]) ** 2)
                    loss = loss - lin_penalty + quad_penalty

            if (not torch.is_grad_enabled()) or (not getattr(loss, "requires_grad", False)):
                first_param = next((p for p in net.parameters()), None)
                fp_rg = None if first_param is None else first_param.requires_grad
                raise RuntimeError(
                    f"Detached training loss: grad_enabled={torch.is_grad_enabled()} "
                    f"loss.requires_grad={getattr(loss,'requires_grad',None)} "
                    f"first_param.requires_grad={fp_rg}"
                )

            try:
                loss.backward()
            except Exception as e:
                print(f"[TRAIN ERROR] backward at step={step}: {e}")
                traceback.print_exc()
                try:
                    nz = sum(int((p.grad is not None) and p.grad.isfinite().all().item()) for p in net.parameters())
                    print(f"[TRAIN DEBUG] non-None finite grads after backward (partial) = {nz}")
                except Exception:
                    pass
                raise

            if clip:
                try:
                    torch.nn.utils.clip_grad_value_(net.parameters(), clip)
                except Exception as e:
                    print(f"[TRAIN ERROR] grad clip at step={step}: {e}")
                    traceback.print_exc()
                    raise

            try:
                optimizer.step()
            except Exception as e:
                print(f"[TRAIN ERROR] optimizer.step at step={step}: {e}")
                traceback.print_exc()
                raise

            avg_loss += float(loss.detach().cpu())
            total += images.size(0)

        if _ds_loss_cnt > 0:
            _per_exit = [float(f"{s / _ds_loss_cnt:.4f}") for s in _ds_loss_sum]
            print(f"[DEEPSTAB] lid={max_exit_layer} round={round} "
                  f"per-exit train_loss={_per_exit}")

        return avg_loss / max(total, 1)

    except Exception as e:
        print(f"[TRAIN FATAL] lid={max_exit_layer} round={round} aborted: {e}")
        traceback.print_exc()
        raise


def last_good_train(
    net,
    max_exit_layer,
    trainloader,
    valloader,
    optimizer,
    finetune_batch,
    device: str,
    round: int,
    kl_ramp_rounds: int = 0,
    exit_weighting: str = 'uniform',
    mu: float = 0,
    kl_loss: str = '',
    kl_weight=None,
    kl_softmax_temp=1.0,
    aggregation='fedavg',
    prev_grads=None,
    global_params=None,
    feddyn_alpha=0.0,
    clip=1,
    *,
    trainable_keys=None,
    inclusivefl: bool = False,
    inclusive_weights=None,
    inclusive_gamma: float = 0.7,
    inclusive_norm: str = "sum",
):
    if finetune_batch == 0:
        return 0.0

    import torch
    torch.set_grad_enabled(True)
    net.train()
    enforce_black_box_constraints(net, trainable_keys, stage="train")

    if sum(1 for _, p in net.named_parameters() if p.requires_grad) == 0:
        raise RuntimeError("No trainable params selected for this step (empty keyset).")

    criterion = torch.nn.CrossEntropyLoss()
    trainable_keys_set = set(trainable_keys or [])

    if aggregation == 'feddyn':
        assert prev_grads is not None and global_params is not None
        for k in list(prev_grads.keys()):
            prev_grads[k] = prev_grads[k].to(device)
        for k in list(global_params.keys()):
            global_params[k] = global_params[k].to(device)

    last_round_model = copy.deepcopy(net) if mu > 0 else None

    use_scalefl = str(kl_loss).lower() in ("scalefl", "scale")
    T = float(kl_softmax_temp) if kl_softmax_temp is not None else 1.0
    alpha = float(kl_weight) if kl_weight is not None else 0.5

    avg_loss, total = 0.0, 0
    trainloader = iter(cycle(trainloader))

    for _ in range(finetune_batch):
        images, labels = next(trainloader)
        images, labels = images.to(device), labels.to(device)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            net.zero_grad(set_to_none=True)

        if images.size(1) == 1:
            images = images.expand(-1, 3, images.shape[2], images.shape[3])

        outputs = net(images)
        if torch.is_tensor(outputs):
            outputs = [outputs]

        if use_scalefl and outputs:
            loss = _scalefl_loss(outputs, labels, T=T, alpha=alpha)

        elif inclusivefl and outputs:
            L = len(outputs)
            if inclusive_weights is None:
                ws = [inclusive_gamma ** (L - 1 - i) for i in range(L)]
            else:
                if isinstance(inclusive_weights, (int, float)):
                    ws = [float(inclusive_weights)] * L
                else:
                    ws = list(inclusive_weights)
                    if len(ws) != L:
                        if len(ws) == 1:
                            ws = [float(ws[0])] * L
                        else:
                            raise ValueError(f"Inclusive weights length {len(ws)} != exits {L}")
            if inclusive_norm == "mean":
                s = sum(ws) if sum(ws) > 0 else 1.0
                ws = [w / s * L for w in ws]
            loss_terms = [criterion(out, labels) * float(ws[i]) for i, out in enumerate(outputs)]
            loss = torch.stack(loss_terms).sum()
        else:
            final_output = outputs[-1] if outputs else None
            loss = criterion(final_output, labels)

        if mu > 0:
            proximal_term = 0.0
            for w, w_t in zip(net.parameters(), last_round_model.parameters()):
                proximal_term = proximal_term + (w - w_t).norm(2)
            loss = loss + (mu / 2) * proximal_term

        if aggregation == 'feddyn' and trainable_keys_set:
            for k, param in net.named_parameters():
                if k not in trainable_keys_set:
                    continue
                if (k not in prev_grads) or (k not in global_params):
                    continue
                curr_param = param.flatten()
                assert prev_grads[k].numel() == curr_param.numel()
                lin_penalty = torch.dot(curr_param, prev_grads[k])
                quad_penalty = feddyn_alpha / 2.0 * torch.sum((curr_param - global_params[k]) ** 2)
                loss = loss - lin_penalty + quad_penalty

        if (not torch.is_grad_enabled()) or (not getattr(loss, "requires_grad", False)):
            first_param = next((p for p in net.parameters()), None)
            fp_rg = None if first_param is None else first_param.requires_grad
            raise RuntimeError(
                f"Detached training loss: grad_enabled={torch.is_grad_enabled()} "
                f"loss.requires_grad={getattr(loss,'requires_grad',None)} "
                f"first_param.requires_grad={fp_rg}"
            )

        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_value_(net.parameters(), clip)
        optimizer.step()

        avg_loss += float(loss.detach().cpu())
        total += images.size(0)

    return avg_loss / max(total, 1)


def _shape_fingerprint(model: torch.nn.Module, limit=6):
    fp = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            w = getattr(m, "weight", None)
            if w is not None:
                fp.append((name, tuple(w.shape)))
        if isinstance(m, torch.nn.BatchNorm2d):
            w = getattr(m, "weight", None)
            if w is not None:
                fp.append((name, ("bn", w.numel())))
        if len(fp) >= limit:
            break
    n_params = sum(p.numel() for p in model.parameters())
    return fp, n_params


class ReeFLClassificationClient(ClassificationClient):
    def __init__(
        self,
        cid: str,
        lid: int,
        width_scale: float,
        ckp: AttrDict,
        *args,
        kl_loss: str = '',
        kl_consistency_weight: int = 300,
        kl_weight=None,
        kl_softmax_temp=1.0,
        kl_ramp_rounds: int = 0,
        exit_weighting: str = 'uniform',
        aggregation: str = 'fedavg',
        clip=1.0,
        **kwargs
    ):
        super().__init__(cid, ckp, *args, **kwargs)

        self.lid = lid
        self.width_scale = width_scale
        self.kl_loss = kl_loss
        self.kl_consistency_weight = kl_consistency_weight
        self.kl_weight = kl_weight
        self.kl_softmax_temp = kl_softmax_temp
        self.kl_ramp_rounds = int(kl_ramp_rounds)
        self.exit_weighting = str(exit_weighting)
        self.aggregation = aggregation
        self.clip = clip

        assert self.aggregation in ['fedavg', 'feddyn']
        assert self.kl_loss in ['', 'forward', 'all', 'dynamic', 'dynamic_ma', 'depthfl', 'mutual', 'diffrevkl']
        self.val_set = self.kl_loss == 'dynamic'

        app_args = getattr(getattr(self.ckp, "config", AttrDict()), "app", AttrDict())
        app_args = getattr(app_args, "args", AttrDict())
        self.send_full_local_state = bool(getattr(app_args, "send_full_local_state", False))

        self.train_all_exits = False
        self.inclusive_gamma = 1.0
        self.inclusive_norm  = "sum"
        self.inclusive_weights_cfg = None
        try:
            mode = str(getattr(app_args, "training_loss", "exclusive")).lower()
            if mode in ("depthfl", "all_exits", "all", "inclusive"):
                self.train_all_exits = True
            else:
                self.train_all_exits = False

            self.inclusive_gamma = float(getattr(app_args, "inclusive_gamma", 1.0))
            self.inclusive_norm  = str(getattr(app_args, "inclusive_norm", "sum")).lower()
            w = getattr(app_args, "inclusive_weights", None)
            if w is not None:
                if isinstance(w, (list, tuple)):
                    self.inclusive_weights_cfg = [float(x) for x in w]
                else:
                    self.inclusive_weights_cfg = float(w)
        except Exception:
            pass

        self._modes_per_exit = _parse_modes(getattr(app_args, "pruning_mode", None))
        self.depth_training = False
        try:
            if self._modes_per_exit:
                mode_here = self._modes_per_exit[self.lid] if len(self._modes_per_exit) > self.lid else self._modes_per_exit[0]
                self.depth_training = (str(mode_here).lower() == "depth")
        except Exception:
            self.depth_training = False

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        net_args['last_exit_only'] = not self.train_all_exits
        if "ee_layer_locations" in net_args and net_args["ee_layer_locations"] is not None:
            net_args["ee_layer_locations"] = _coerce_list_arg(net_args["ee_layer_locations"])[: self.lid + 1]

        all_blks_to_exit = self.net.blks_to_exit
        self._total_exits_global = len(all_blks_to_exit)
        if self.lid >= self._total_exits_global:
            raise ValueError(f"Client {self.cid}: lid {self.lid} out of bounds for {self._total_exits_global} exits.")

        blk_to_exit = all_blks_to_exit[self.lid]
        net_args['depth'] = blk_to_exit + 1
        net_args['blks_to_exit'] = all_blks_to_exit[: self.lid + 1]
        net_args['no_of_exits'] = self.lid + 1
        net_args['width_scale'] = self.width_scale

        self.net = arch_fn(device=self.device, **net_args)
        setattr(self.net, "last_exit_only", bool(net_args.get("last_exit_only", True)))

        static_bn = bool(getattr(self.ckp.config.app.args, "static_bn", True))
        if static_bn:
            disable_bn_tracking(self.net)
            print(f"[client {self.cid}] BN tracking DISABLED (static_bn=True, ScaleFL mode)")

        assert len(getattr(self.net, "blks_to_exit")) == self.lid + 1, f"blks_to_exit mismatch for lid={self.lid}"
        if hasattr(self.net, "exit_heads"):
            assert len(self.net.exit_heads) == self.lid + 1, f"exit_heads mismatch for lid={self.lid}"

        local_exit_idx = len(self.net.blks_to_exit) - 1
        if local_exit_idx < 0:
            raise RuntimeError(f"[client {self.cid}] sub-model has no exits (blks_to_exit={self.net.blks_to_exit})")
        self._head_prefix = f"exit_heads.{local_exit_idx}."

        keys_all = list(self.net.trainable_state_dict_keys)
        sd_all_keys = list(self.net.state_dict().keys())

        import os as _os_ch
        _ch_on = _os_ch.environ.get("SNOWFL_COLLOC_EXIT_NORM", "1") not in ("0", "off", "false")
        try:
            _tl = str(getattr(self.ckp.config.app.args, "training_loss", "inclusive")).strip().lower()
        except Exception:
            _tl = "inclusive"
        _excl = (_tl == "exclusive")
        _has_norms = any(k.startswith("exit_norms.") for k in sd_all_keys)
        _colloc_head = bool(_ch_on and _excl and _has_norms and len(set(all_blks_to_exit)) == 1)
        if _colloc_head:
            head_prefixes = [f"exit_heads.{local_exit_idx}."]
            if str(self.cid) == "0":
                print(f"[COLLOC-HEAD] client: exclusive + collocated {list(all_blks_to_exit)} -> "
                      f"payload owns ONE head exit_heads.{local_exit_idx} (mirrors server)")
        else:
            head_prefixes = [f"exit_heads.{j}." for j in range(local_exit_idx + 1)]

        def _is_allowed_head(k: str) -> bool:
            if not k.startswith("exit_heads."):
                return True
            return any(k.startswith(p) for p in head_prefixes)

        import os as _os_cn
        _colloc_on = _os_cn.environ.get("SNOWFL_COLLOC_EXIT_NORM", "1") not in ("0", "off", "false")
        self._colloc_norms = bool(_colloc_on and len(set(all_blks_to_exit)) == 1)
        self._norm_prefix = f"exit_norms.{local_exit_idx}."
        if self._colloc_norms and str(self.cid) == "0":
            print(f"[COLLOC-NORM] client: collocated exits {list(all_blks_to_exit)} -> "
                  f"exit_norms.{{g}} masked per-tier (one head+norm per tier)")

        def _allowed_prog(k: str) -> bool:
            if k.startswith("exit_heads."):
                return k.startswith(self._head_prefix)
            if self._colloc_norms and k.startswith("exit_norms."):
                return k.startswith(self._norm_prefix)
            return True

        if self.train_all_exits:
            self.local_sd_keys   = [k for k in keys_all   if _is_allowed_head(k)]
            self.local_full_keys = [k for k in sd_all_keys if _is_allowed_head(k) and (not k.endswith("num_batches_tracked"))]
            self.head_only_keys  = [k for k in keys_all if k.startswith(head_prefixes[-1])]
        else:
            self.local_sd_keys   = [k for k in keys_all    if _allowed_prog(k)]
            self.local_full_keys = [k for k in sd_all_keys if _allowed_prog(k) and (not k.endswith("num_batches_tracked"))]
            self.head_only_keys  = [k for k in keys_all if k.startswith(self._head_prefix)]

        self.trainable_state_keys = self.local_sd_keys

        self.is_deepest = (self.lid == self._total_exits_global - 1)

        fp, n_params = _shape_fingerprint(self.net, limit=8)
        print(
            f"[client {self.cid}] build exit={self.lid} depth={net_args['depth']} "
            f"width={net_args['width_scale']:.3f} params={n_params} "
            f"keycount={len(self.local_sd_keys)} fp={fp}"
        )
        print(
            f"[client {self.cid}] lid={self.lid} local_exit_idx={local_exit_idx} "
            f"local_keys={len(self.local_sd_keys)} (first={self.local_sd_keys[:3]})"
        )
        print(f"[client {self.cid}] last_exit_only={getattr(self.net,'last_exit_only',None)} "
            f"(train_all_exits={self.train_all_exits}, kl_loss={self.kl_loss})")

        self._eval_arch_fn = arch_fn
        self._eval_net_args = copy.deepcopy(net_args)

        self.feddyn_alpha = 0.0
        self.prev_grads = None
        if self.aggregation == 'feddyn':
            self.feddyn_alpha = self.ckp.config.server.strategy.args.alpha
            self.prev_grads_filepath = os.path.join(self.ckp.run_dir, f'prev_grads/{self.cid}')
            self.prev_grads = self.ckp.offline_load(self.prev_grads_filepath)
            if self.prev_grads is None:
                self.prev_grads = {
                    k: torch.zeros(v.numel()) for (k, v) in self.net.named_parameters()
                    if k in self.trainable_state_keys
                }
        self.allow_shape_mismatch = True
        self._recv_shapes = {}

    def __get_parameters(self, config=None):
        sd = self.net.state_dict()
        if hasattr(self, "_payload_keys") and self._payload_keys:
            keys = self._payload_keys
        else:
            keys = getattr(self, "local_sd_keys", None) or list(sd.keys())

        arrs = []
        for k in keys:
            if k not in sd:
                continue
            arrs.append(sd[k].detach().cpu().numpy())
        return arrs

    def get_parameters(self, config=None):
        sd = self.net.state_dict()
        keys = getattr(self, "_payload_keys", None) or self.local_sd_keys
        out = []
        for k in keys:
            if k not in sd:
                continue
            arr = sd[k].detach().cpu().numpy()
            shp = getattr(self, "_recv_shapes", {}).get(k, None)
            if shp and tuple(arr.shape) != tuple(shp):
                if ('gru_layers.' in k) and arr.ndim >= 1 and len(shp) >= 1 \
                   and arr.shape[0] % 3 == 0 and shp[0] % 3 == 0 and arr.shape[0] != shp[0]:
                    logger.error(f"[GRU-PAD]{k}: fused-gate dim0 mismatch {arr.shape[0]}->{shp[0]} - "
                                 f"contiguous prefix would shear gates; keeping tensor UNPADDED (server must gate-map)")
                    out.append(arr); continue
                tmp = np.zeros(shp, dtype=arr.dtype)
                if arr.ndim == len(shp):
                    slices = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, shp))
                    tmp[slices] = arr[slices]
                else:
                    n = min(tmp.size, arr.size)
                    if n > 0:
                        tmp.reshape(-1)[:n] = arr.reshape(-1)[:n]
                arr = tmp
            out.append(arr)
        print(f"[client {self.cid}] GET params: sending {len(out)} arrays (keys_prog_len={len(keys)})")
        return out

    def set_parameters(self, parameters, *, keys_override=None):
        sd = self.net.state_dict()
        keys_train = list(keys_override) if keys_override is not None else self.local_sd_keys

        arrs = None
        if isinstance(parameters, (list, tuple)):
            arrs = list(parameters)
        else:
            try:
                print(f"[client {self.cid}] set_parameters: unsupported params type {type(parameters).__name__}")
                arrs = []
            except Exception:
                arrs = []

        self._recv_shapes = {}

        def _to_tensor(x):
            if torch.is_tensor(x):
                return x.detach().cpu()
            return torch.from_numpy(np.asarray(x))

        def _adapt(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            if list(src.shape) == list(tgt.shape):
                return src.to(dtype=tgt.dtype)
            if src.ndim == tgt.ndim:
                out = torch.zeros_like(tgt, dtype=tgt.dtype)
                slices = tuple(slice(0, min(s, t)) for s, t in zip(src.shape, tgt.shape))
                out[slices] = src[slices].to(dtype=tgt.dtype)
                return out
            if src.numel() == tgt.numel():
                return src.to(dtype=tgt.dtype).reshape(tgt.shape)
            out = torch.zeros_like(tgt, dtype=tgt.dtype)
            n = min(out.numel(), src.numel())
            if n > 0:
                out.view(-1)[:n] = src.to(dtype=tgt.dtype).reshape(-1)[:n]
            return out

        upto = min(len(keys_train), len(arrs))
        if len(keys_train) != len(arrs):
            print(
                f"[client {self.cid}] set_parameters: length mismatch "
                f"(arrays={len(arrs)} vs keys={len(keys_train)}) -> loading first {upto}"
            )
            if hasattr(self, "_payload_keys") and isinstance(self._payload_keys, list):
                self._payload_keys = self._payload_keys[:upto]

        for k, v in zip(keys_train[:upto], arrs[:upto]):
            if k not in sd:
                continue
            t = _to_tensor(v)
            self._recv_shapes[k] = tuple(t.shape)
            sd[k] = _adapt(t, sd[k])

        self.net.load_state_dict(sd, strict=False)

    def _____set_parameters(self, parameters, *, keys_override=None):
        sd = self.net.state_dict()
        arrs = parameters if isinstance(parameters, (list, tuple)) else parameters_to_weights(parameters)
        keys_train = list(keys_override) if keys_override is not None else self.local_sd_keys

        try:
            print(f"[FIT recv] cid={self.cid} lid={self.lid} n_arrays={len(arrs)} "
                f"keys_prog_len={len(keys_train)} "
                f"local_expected={len(getattr(self, 'local_full_keys', [])) or len(self.local_sd_keys)}")
        except Exception:
            pass

        allow_mismatch = bool(getattr(self, "allow_shape_mismatch", False))

        def _to_tensor(x):
            if torch.is_tensor(x):
                return x.detach().cpu()
            return torch.from_numpy(np.asarray(x))

        def _fit_shape(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            if list(src.shape) == list(tgt.shape):
                return src.to(dtype=tgt.dtype)
            if not allow_mismatch:
                raise ValueError(
                    f"[cid={self.cid}] shape mismatch disallowed: recv={tuple(src.shape)} vs model={tuple(tgt.shape)}"
                )
            slices = [slice(0, min(s, t)) for s, t in zip(src.shape, tgt.shape)]
            out = torch.zeros_like(tgt)
            out[tuple(slices)] = src[tuple(slices)].to(dtype=tgt.dtype)
            return out

        for k, v in zip(keys_train, arrs):
            if k not in sd:
                continue
            sd[k] = _fit_shape(_to_tensor(v), sd[k])

        self.net.load_state_dict(sd, strict=False)

    def fit(self, parameters, config):
        try:
            raw_order = (config or {}).get("keys_prog", None)
            order = list(raw_order) if isinstance(raw_order, (list, tuple)) else None
        except Exception:
            order = None
        if not order:
            order = list(self.local_sd_keys)
            print(f"[client {self.cid}] fit(): keys_prog missing -> TRAINABLE payload ({len(order)} keys)")

        try:
            n_in = len(parameters) if isinstance(parameters, (list, tuple)) else f"type={type(parameters).__name__}"
        except Exception:
            n_in = "<unknown>"
        print(f"[client {self.cid}] FIT begin: recv_arrays={n_in} keys_prog_len={len(order)}")

        self._payload_keys = order
        key_sig_now = _sig(self._payload_keys)

        try:
            self.set_parameters(parameters, keys_override=self._payload_keys)
            print(f"[client {self.cid}] FIT after load: mapped {len(self._payload_keys)} keys into local state")
        except Exception as e:
            import traceback
            print(f"[client {self.cid}] ERROR in set_parameters: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self.lid),
                "train_mode": "preload_failed",
                "key_sig": key_sig_now,
                "width_scale": float(self.width_scale),
                "error": "set_parameters_failed",
            }

        round_config = AttrDict(config)
        rnd = int(getattr(round_config, "current_round", 0))

        app_args = getattr(getattr(self.ckp, "config", AttrDict()), "app", AttrDict())
        app_args = getattr(app_args, "args", AttrDict())

        force_prog = bool(getattr(app_args, "reefl_train_prog", True))

        if self.train_all_exits:
            keys_for_training = self.local_sd_keys
            train_mode = "train_all_exits"
        elif force_prog or self.depth_training or self.is_deepest:
            keys_for_training = self.local_sd_keys
            train_mode = "train_prog_exclusive"
        else:
            keys_for_training = self.head_only_keys if not self.is_deepest else self.local_sd_keys
            train_mode = "train_head_only(legacy)" if not self.is_deepest else "train_exclusive_deepest"

        if not keys_for_training:
            live_trainables = [n for n, p in self.net.named_parameters() if p.requires_grad]
            head_prefix = getattr(self, "_head_prefix", f"exit_heads.{(self.lid if hasattr(self, 'lid') else 0)}.")
            cand = [k for k in live_trainables if (not k.startswith("exit_heads.")) or k.startswith(head_prefix)]
            keys_for_training = cand if cand else live_trainables
            train_mode = (train_mode or "") + "+fallback"

        enforce_black_box_constraints(self.net, keys_for_training, stage="train")
        torch.set_grad_enabled(True)
        self.net.train()

        try:
            optim_func = get_func_from_config(self.net_config.optimizer)

            base_lr = float(getattr(round_config, "lr", 0.001))
            head_lr_scale = float(getattr(app_args, "head_lr_scale", 1.0))

            name_to_param = {n: p for n, p in self.net.named_parameters() if p.requires_grad}
            if len(name_to_param) == 0:
                payload = self.get_parameters()
                return payload, 0, {
                    "fed_train_loss": 0.0,
                    "lid": int(self.lid),
                    "train_mode": train_mode,
                    "key_sig": key_sig_now,
                    "width_scale": float(self.width_scale),
                    "note": "no_trainable_layers_for_this_exit",
                    "trained_trunk": 0.0,
                    "payload_len": float(len(self._payload_keys)),
                    "trained_len": 0.0,
                }

            head_names = set(self.head_only_keys)
            trunk_params = [p for n, p in name_to_param.items() if n not in head_names]
            head_params  = [p for n, p in name_to_param.items() if n in head_names]

            if head_lr_scale != 1.0 and head_params and trunk_params:
                param_groups = [
                    {"params": trunk_params, "lr": base_lr},
                    {"params": head_params,  "lr": base_lr * head_lr_scale},
                ]
                lr_used = base_lr
            else:
                param_groups = [{"params": list(name_to_param.values())}]
                lr_used = base_lr * (head_lr_scale if (head_params and not trunk_params) else 1.0)

            opt_args = dict(getattr(self.net_config.optimizer, "args", {}))
            opt_args.pop("lr", None)
            opt_args["lr"] = lr_used
            optimizer = optim_func(param_groups, **opt_args)
        except Exception as e:
            import traceback
            print(f"[client {self.cid}] ERROR creating optimizer: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self.lid),
                "train_mode": "optimizer_init_failed",
                "key_sig": key_sig_now,
                "width_scale": float(self.width_scale),
                "error": "optimizer_init_failed",
            }

        try:
            try:
                num_workers = _safe_num_workers(0)
            except NameError:
                num_workers = len(ray.worker.get_resource_ids().get("CPU", []))

            trainloader = self.dataloader(
                data_pool='train', cid=self.cid, partition='train',
                batch_size=int(self.batch_size), num_workers=num_workers,
                shuffle=True, augment=True
            )
            self.net.to(self.device)
            ds_len = int(len(trainloader.dataset))
            print(f"[client {self.cid}] loader ok: workers={num_workers} dataset_len={ds_len} device={self.device}")
            if ds_len == 0:
                payload = self.get_parameters()
                return payload, 0, {
                    "fed_train_loss": 0.0,
                    "lid": int(self.lid),
                    "train_mode": train_mode,
                    "key_sig": key_sig_now,
                    "width_scale": float(self.width_scale),
                    "note": "empty_client_partition",
                    "trained_trunk": float(int(bool(trunk_params))),
                    "payload_len": float(len(self._payload_keys)),
                    "trained_len": float(len(name_to_param)),
                }
        except Exception as e:
            import traceback
            print(f"[client {self.cid}] ERROR building dataloader: {e}")
            traceback.print_exc()
            return self.get_parameters(), 0, {
                "fed_train_loss": float("nan"),
                "lid": int(self.lid),
                "train_mode": "dataloader_build_failed",
                "key_sig": key_sig_now,
                "width_scale": float(self.width_scale),
                "error": "dataloader_build_failed",
            }

        deepest_epoch_scale = float(getattr(app_args, "deepest_epoch_scale", 1.0))
        effective_epochs = self.local_epochs * (deepest_epoch_scale if self.is_deepest else 1.0)
        total_fb = epochs_to_batches(effective_epochs, ds_len, self.batch_size)
        if total_fb == 0:
            payload = self.get_parameters()
            return payload, ds_len, {
                "fed_train_loss": 0.0,
                "lid": int(self.lid),
                "train_mode": train_mode,
                "key_sig": key_sig_now,
                "width_scale": float(self.width_scale),
                "note": "zero_steps",
                "trained_trunk": float(int(bool(trunk_params))),
                "payload_len": float(len(self._payload_keys)),
                "trained_len": float(len(name_to_param)),
            }

        print(f"[client {self.cid}] about to TRAIN: steps={int(total_fb)} lr={lr_used} mode={train_mode}")
        loss = train(
            self.net, self.lid, trainloader, None,
            optimizer=optimizer,
            finetune_batch=int(total_fb),
            device=self.device,
            round=rnd,
            kl_ramp_rounds=int(getattr(self, 'kl_ramp_rounds', 0)),
            exit_weighting=str(getattr(self, 'exit_weighting', 'uniform')),
            mu=self.fedprox_mu,
            kl_loss=self.kl_loss,
            kl_weight=(self.kl_weight if self.kl_weight is not None else self.kl_consistency_weight),
            kl_softmax_temp=self.kl_softmax_temp,
            trainable_keys=list(name_to_param.keys()),
            aggregation=self.aggregation,
            prev_grads=self.prev_grads,
            global_params=None,
            feddyn_alpha=getattr(self, "feddyn_alpha", 0.0),
            clip=self.clip,
            inclusivefl=self.train_all_exits,
            inclusive_weights=self.inclusive_weights_cfg,
            inclusive_gamma=self.inclusive_gamma,
            inclusive_norm=self.inclusive_norm,
        )

        sd = self.net.state_dict()
        payload = [sd[k].detach().cpu().numpy() for k in self._payload_keys if k in sd]
        if len(payload) != len(self._payload_keys):
            payload = [sd[k].detach().cpu().numpy() for k in self._payload_keys if k in sd]

        return payload, ds_len, {
            "fed_train_loss": float(loss),
            "lid": int(self.lid),
            "train_mode": train_mode,
            "key_sig": key_sig_now,
            "width_scale": float(self.width_scale),
            "trained_trunk": float(int(bool(trunk_params))),
            "payload_len": float(len(self._payload_keys)),
            "trained_len": float(len(name_to_param)),
        }

    def evaluate(self, parameters, config):
        order = None

        try:
            raw_order = (config or {}).get("keys_prog", None)
            order = list(raw_order) if isinstance(raw_order, (list, tuple)) else None
        except Exception:
            order = None
        if not order:
            order = list(self.local_sd_keys)
            print(f"[client {self.cid}] evaluate(): keys_prog missing -> using FULL local state ({len(order)} keys)")

        self._payload_keys = order if order else (
            self.local_full_keys if getattr(self, "send_full_local_state", False) else self.local_sd_keys
        )
        self.set_parameters(parameters, keys_override=self._payload_keys)

        round_config = AttrDict(config)
        num_workers = len(ray.worker.get_resource_ids().get("CPU", []))

        eval_net = self._eval_arch_fn(device="cpu", **self._eval_net_args)

        static_bn = bool(getattr(self.ckp.config.app.args, "static_bn", True))
        if static_bn:
            disable_bn_tracking(eval_net)

        with torch.no_grad():
            eval_net.load_state_dict(copy.deepcopy(self.net.state_dict()), strict=True)
        eval_net.to(self.device)
        for p in eval_net.parameters():
            p.requires_grad = False
        enforce_black_box_constraints(eval_net, [], stage="eval")

        testloader = self.dataloader(
            data_pool='test', cid=self.cid, partition='test',
            batch_size=50, augment=False, num_workers=num_workers
        )

        with torch.inference_mode():
            results = ree_early_exit_test(eval_net, self.lid, testloader, device=self.device)

        if self.lid in results:
            out = results[self.lid]
        else:
            out = results[min(self.lid, max(results.keys()))]
        loss = float(out['loss'])
        acc  = float(out['accuracy'])

        metrics = {
            f'ps_test_acc_exit{self.lid}': acc,
            f'ps_test_loss_exit{self.lid}': loss,
            "accuracy": acc,
        }
        return loss, len(testloader.dataset), metrics
