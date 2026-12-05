import flwr as fl
import numpy as np
import torch
import torch.nn as nn
import math
import copy
import os
from typing import Dict, Callable, Optional, Tuple
from flwr.server.server import Server
from flwr.server.history import History
from flwr.common import weights_to_parameters

from collections import OrderedDict, defaultdict
from src.apps import ClassificationApp
from src.apps.app_utils import cosine_decay_with_warmup
from src.models.model_utils import set_weights, set_partial_weights
from src.apps.clients import ree_early_exit_test
from src.utils import get_func_from_config
import string
from src.models.snip_utils import debug_dump_snip

import logging
logger = logging.getLogger(__name__)


def _try_slice_reload_pruned_head_weight(
    key, source_tensor, target_tensor, exit_i, context, snip_mask=None,
):
    import torch as _torch
    if not key.startswith(f"exit_heads.{int(exit_i)}."):
        return None, None, "not-active-exit"
    if ".features." not in key:
        return None, None, "not-features-conv"
    try:
        if source_tensor.ndim != 4 or target_tensor.ndim != 4:
            return None, None, "ndim-not-4"
    except AttributeError:
        return None, None, "no-ndim"
    s_oc, s_ic, s_kh, s_kw = source_tensor.shape
    t_oc, t_ic, t_kh, t_kw = target_tensor.shape
    if (s_kh, s_kw) != (t_kh, t_kw):
        return None, None, f"kernel-mismatch src=({s_kh},{s_kw}) tgt=({t_kh},{t_kw})"
    if s_oc < t_oc or s_ic < t_ic:
        return None, None, f"src-smaller src=[{s_oc},{s_ic}] tgt=[{t_oc},{t_ic}]"

    if snip_mask is not None:
        try:
            if isinstance(snip_mask, _torch.Tensor):
                tap_idx_list = [int(x) for x in snip_mask.detach().cpu().tolist()]
            else:
                tap_idx_list = [int(x) for x in snip_mask]
        except Exception as _e:
            return None, None, f"tap-bad-type:{type(snip_mask).__name__}"
        if len(tap_idx_list) != t_ic:
            return None, None, (
                f"tap-len-mismatch len(tap)={len(tap_idx_list)} tgt_ic={t_ic} "
                f"src_ic={s_ic} key={key}"
            )
        if any(i < 0 or i >= s_ic for i in tap_idx_list):
            _bad = [i for i in tap_idx_list if i < 0 or i >= s_ic][:4]
            return None, None, f"tap-out-of-range bad={_bad} src_ic={s_ic}"
        idx_t = _torch.as_tensor(tap_idx_list, dtype=_torch.long,
                                 device=source_tensor.device)
        sliced = source_tensor.index_select(dim=1, index=idx_t)
        method = "snip-index-select"
        if s_oc != t_oc:
            sliced = sliced[:t_oc, :, :, :]
            method = "snip-index-select+out-prefix"
        assert tuple(sliced.shape) == tuple(target_tensor.shape), (
            f"slice produced wrong shape: {sliced.shape} != {target_tensor.shape}"
        )
        return sliced, method, None

    if s_ic != t_ic:
        return None, None, (
            f"no-tap-prefix-unsafe src_ic={s_ic} tgt_ic={t_ic} "
            f"(would silently mis-index without snip_mask)"
        )
    sliced = source_tensor[:t_oc, :, :, :]
    assert tuple(sliced.shape) == tuple(target_tensor.shape)
    return sliced, "fallback-prefix-slice[NO_SNIP_TAP]", None


def _try_index_reload_pruned_trunk_key(
    key, source_tensor, target_tensor, index_entry, context,
):
    import torch as _torch
    if index_entry is None:
        return None, None, "no-index-entry"
    kind = index_entry.get("kind")
    out_idx = index_entry.get("out_idx")
    in_idx  = index_entry.get("in_idx")

    try:
        if not hasattr(source_tensor, "shape"):
            return None, None, "no-shape"
    except Exception:
        return None, None, "bad-source"

    if kind == "scalar":
        return None, None, "scalar-handled-by-exact-shape"

    if kind == "conv4d":
        if source_tensor.ndim != 4 or target_tensor.ndim != 4:
            return None, None, f"ndim-not-4 src={source_tensor.ndim} tgt={target_tensor.ndim}"
        if out_idx is None or in_idx is None:
            return None, None, "missing-idx-for-conv4d"
        s_oc, s_ic, s_kh, s_kw = source_tensor.shape
        t_oc, t_ic, t_kh, t_kw = target_tensor.shape
        if (s_kh, s_kw) != (t_kh, t_kw):
            return None, None, f"kernel-mismatch src=({s_kh},{s_kw}) tgt=({t_kh},{t_kw})"
        if len(out_idx) != t_oc:
            return None, None, f"out-len-mismatch len(out_idx)={len(out_idx)} tgt_oc={t_oc}"
        if len(in_idx) != t_ic:
            return None, None, f"in-len-mismatch len(in_idx)={len(in_idx)} tgt_ic={t_ic}"
        if any(i < 0 or i >= s_oc for i in out_idx):
            return None, None, f"out-idx-OOR src_oc={s_oc}"
        if any(i < 0 or i >= s_ic for i in in_idx):
            return None, None, f"in-idx-OOR src_ic={s_ic}"
        out_t = _torch.as_tensor(out_idx, dtype=_torch.long, device=source_tensor.device)
        in_t  = _torch.as_tensor(in_idx,  dtype=_torch.long, device=source_tensor.device)
        sliced = source_tensor.index_select(0, out_t).index_select(1, in_t)
        assert tuple(sliced.shape) == tuple(target_tensor.shape), \
            f"conv4d sliced shape {sliced.shape} != target {target_tensor.shape}"
        return sliced, "conv4d-index-select", None

    if kind == "bn1d" or kind == "bias1d":
        if source_tensor.ndim != 1 or target_tensor.ndim != 1:
            return None, None, f"ndim-not-1 src={source_tensor.ndim} tgt={target_tensor.ndim}"
        if out_idx is None:
            return None, None, f"missing-idx-for-{kind}"
        s_c = source_tensor.shape[0]
        t_c = target_tensor.shape[0]
        if len(out_idx) != t_c:
            return None, None, f"len-mismatch len(out_idx)={len(out_idx)} tgt_c={t_c} (kind={kind})"
        if any(i < 0 or i >= s_c for i in out_idx):
            return None, None, f"{kind}-idx-OOR src_c={s_c}"
        out_t = _torch.as_tensor(out_idx, dtype=_torch.long, device=source_tensor.device)
        sliced = source_tensor.index_select(0, out_t)
        assert tuple(sliced.shape) == tuple(target_tensor.shape)
        return sliced, f"{kind}-index-select", None

    return None, None, f"unknown-kind:{kind}"


def _validate_pruned_head_reload(pruned_model_keys, source_keys, loaded_keys,
                                  mismatched_keys, exit_i, context):
    model_keys = list(pruned_model_keys)
    required = sorted(k for k in model_keys if k.startswith(f"exit_heads.{int(exit_i)}."))
    if not required:
        return
    src_keys = set(source_keys)
    mm_keys = set(mismatched_keys)
    ok_keys = set(loaded_keys)
    missing_from_src = [k for k in required if k not in src_keys]
    bad_shape = [k for k in required if k in mm_keys]
    not_reloaded = [k for k in required if k not in ok_keys]
    problems = sorted(set(missing_from_src) | set(bad_shape) | set(not_reloaded))
    if problems:
        nearby = sorted(k for k in model_keys if k.startswith("exit_heads."))[:8]
        raise RuntimeError(
            f"[exit {exit_i}] context={context}: "
            f"{len(problems)}/{len(required)} active-exit-head key(s) NOT successfully "
            f"reloaded after hard_prune. Per-exit eval would read RANDOM head weights "
            f"(the documented '10% accuracy' failure at line 466).\n"
            f"  missing_from_source: {missing_from_src[:6]}\n"
            f"  shape_mismatch    : {bad_shape[:6]}\n"
            f"  not_reloaded      : {not_reloaded[:6]}\n"
            f"  nearby exit_heads keys in pruned model: {nearby}"
        )


class ReeFLClassificationApp(ClassificationApp):
    def __init__(self, *args, mode='multi_tier', save_log_file=True, width_scaling=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert mode in ['maximum', 'multi_tier']
        self.server_snip_masks = bool(getattr(self.ckp.config.app.args, "server_snip_masks", True))
        self.mode = mode
        self.save_log_file = save_log_file
        self.no_of_exits = self.ckp.config.models.net.args.no_of_exits
        self.no_of_clients = self.ckp.config.simulation.num_clients
        self.width_scaling = width_scaling
        if self.width_scaling:
            assert len(self.width_scaling) == self.no_of_exits, 'no. of width scales must match no. of exits.'

        if self.mode == 'multi_tier':
            self.client_max_exit_layers = {str(i): i % self.no_of_exits for i in range(self.no_of_clients)}
            if self.width_scaling:
                self.client_width_scales = {str(i): self.width_scaling[i % len(self.width_scaling)] for i in range(self.no_of_clients)}
        self.pruning_mode = list(getattr(self.ckp.config.app.args, "pruning_mode", []))
        self._snip_masks = {}

        if any(str(m).lower() == "snip" for m in self.pruning_mode):
            logger.info(f"[APP]SNIP enabled for evaluation: pruning_mode={self.pruning_mode}")

    def _force_width_one(self) -> bool:
        try:
            app_args = getattr(self.ckp.config.app, "args", None)
            if app_args is not None and getattr(app_args, "strict_width_one", None) is not None:
                return bool(app_args.strict_width_one)
        except Exception:
            pass

        try:
            strat_path = str(getattr(self.ckp.config.server.strategy, "class", "")).lower()
            return "reefl" in strat_path
        except Exception:
            return False

    def _pruning_uses_snip(self) -> bool:
        try:
            return any(str(m).lower() == "snip" for m in (self.pruning_mode or []))
        except Exception:
            return False

    def get_fit_config_fn(self):
        def fit_config_fn(rnd: int) -> Dict[str, str]:
            fit_config = self.ckp.config.app.on_fit

            if fit_config.cos_lr_decay:
                _warmup_steps = int(getattr(fit_config, 'warmup_steps', 0) or 0)
                _warmup_lr    = float(getattr(fit_config, 'warmup_lr', 0.0) or 0.0)
                _lr_h = int(getattr(self.ckp.config.app.run, 'lr_decay_total_steps', 0) or 0)
                if _lr_h <= 0:
                    _lr_h = int(self.ckp.config.app.run.num_rounds)
                current_lr = cosine_decay_with_warmup(rnd,
                                learning_rate_base=fit_config.start_lr,
                                total_steps=_lr_h,
                                minimum_learning_rate=fit_config.min_lr,
                                warmup_learning_rate=_warmup_lr,
                                warmup_steps=_warmup_steps,
                                hold_base_rate_steps=0.)
            else:
                current_lr = fit_config.start_lr

            client_config = {
                "lr": current_lr,
                "current_round": rnd,
                }
            return client_config

        return fit_config_fn

    def get_evaluate_config_fn(self):
        def evaluate_config_fn(rnd: int) -> Dict[str, str]:
            eval_config = self.ckp.config.app.on_evaluate

            client_config = {
                "lr": eval_config.lr,
                "current_round": rnd,
                "finetune_epochs": eval_config.finetune_epochs }
            return client_config

        return evaluate_config_fn

    def get_client_fn(self):
        client_ctor = get_func_from_config(self.app_config.client)
        nof = int(getattr(self, "no_of_exits", 1))
        width_scaling_cfg = getattr(self, "width_scaling", None)

        force_width_one = self._force_width_one()

        def _pick_lid(cid: str) -> int:
            if getattr(self, "mode", "multi_tier") == "maximum":
                return max(0, nof - 1)
            return int(self.client_max_exit_layers.get(cid, int(cid) % max(1, nof))) \
                if hasattr(self, "client_max_exit_layers") else int(cid) % max(1, nof)

        def _pick_width(cid: str, lid: int) -> float:
            if force_width_one:
                return 1.0
            if hasattr(self, "client_width_scales") and self.client_width_scales:
                return float(self.client_width_scales.get(cid, 1.0))
            if width_scaling_cfg and len(width_scaling_cfg) > lid:
                return float(width_scaling_cfg[lid])
            return 1.0

        def client_fn(cid: string):
            lid   = _pick_lid(cid)
            width = _pick_width(cid, lid)

            kwargs = dict(self.app_config.client.args)

            shape = {}
            if not self.server_snip_masks and hasattr(self, "exit_shape") and callable(self.exit_shape):
                try:
                    shape = self.exit_shape(lid) or {}
                    if "snip_mask" in shape and isinstance(shape["snip_mask"], dict) and shape["snip_mask"]:
                        kwargs["snip_mask"] = shape["snip_mask"]
                    if "width_scale" in shape:
                        width = float(shape["width_scale"])
                except Exception as e:
                    logger.warning(f"[get_client_fn] exit_shape failed for lid={lid}: {e}")

            kwargs.pop("width_scale", None)

            if force_width_one:
                kwargs.pop("kl_loss", None)
                kwargs.pop("kl_consistency_weight", None)
                kwargs.pop("kl_softmax_temp", None)

            use_snip_here = "snip_mask" in kwargs
            kwargs["allow_shape_mismatch"] = (not force_width_one) or use_snip_here

            return client_ctor(cid, lid, width, self.ckp, **kwargs)

        return client_fn

    def get_eval_fn(self):
        from copy import deepcopy

        def evaluate(*args):
            if len(args) < 2:
                raise TypeError("evaluate expects at least (weights, partition)")

            import os
            import numpy as np
            import torch
            from src.utils import get_func_from_config
            from src.apps.clients import ree_early_exit_test

            weights      = args[0]
            partition    = args[1]
            exit_i       = None
            blk_to_exit  = None
            blks_to_exit = None
            local_keys   = None
            width_scale_override = None

            if len(args) >= 3 and isinstance(args[2], (int, np.integer)):
                exit_i = int(args[2])

            if len(args) >= 4:
                a3 = args[3]
                if isinstance(a3, (list, tuple)):
                    blks_to_exit = list(a3)
                elif a3 is not None:
                    blk_to_exit = int(a3)

            if len(args) >= 5 and isinstance(args[4], (list, tuple)):
                local_keys = list(args[4])

            if len(args) >= 6 and isinstance(args[5], (float, int, np.floating, np.integer)):
                width_scale_override = float(args[5])

            is_snip_exit = False
            try:
                _pm = getattr(self.ckp.config.app.args, 'pruning_mode', None)
                if _pm is not None and exit_i is not None:
                    if isinstance(_pm, (list, tuple)) and exit_i < len(_pm):
                        is_snip_exit = str(_pm[exit_i]).lower() == 'snip'
                    elif isinstance(_pm, str):
                        is_snip_exit = _pm.lower() == 'snip'
            except Exception:
                pass

            cfg_dev = getattr(getattr(self.ckp.config, "app", {}), "eval_fn", None)
            cfg_dev = getattr(cfg_dev, "device", None) if cfg_dev is not None else None
            if cfg_dev is not None:
                device = str(cfg_dev)
            else:
                device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.backends.cudnn.benchmark = (__import__("os").environ.get("SNOWFL_DETERMINISTIC","0") != "1")

            _vu_fast = (str(partition) == "val"
                        and (os.environ.get("SNOWFL_OWEN_VAL_UTIL", "") == "1"
                             or os.environ.get("SNOWFL_OWEN_VALTARGET", "") == "1")
                        and os.environ.get("SNOWFL_OWEN_VU_FAST", "1") == "1"
                        and not is_snip_exit)
            if _vu_fast:
                try:
                    _vugeom = (int(exit_i) if exit_i is not None else -1,
                               float(width_scale_override) if width_scale_override is not None else -1.0,
                               len(local_keys) if local_keys else -1)
                    _vm = getattr(self, "_vu_model", None)
                    _vxy = getattr(self, "_vu_val_xy", None)
                    if _vm is not None and _vxy is not None and getattr(self, "_vu_geom", None) == _vugeom:
                        _sd = {k: torch.from_numpy(np.asarray(w)) for k, w in zip(local_keys, weights)}
                        _vm.load_state_dict(_sd, strict=False)
                        _vm.eval()
                        _vlosses = {}
                        with torch.inference_mode():
                            _VX, _VY = _vxy
                            for _b0 in range(0, int(_VX.shape[0]), 512):
                                _xb = _VX[_b0:_b0 + 512]
                                _yb = _VY[_b0:_b0 + 512]
                                _ob = _vm(_xb)
                                if not isinstance(_ob, (list, tuple)):
                                    _ob = [_ob]
                                for _ei, _lg in enumerate(_ob):
                                    _ls = torch.nn.functional.cross_entropy(_lg, _yb, reduction="sum")
                                    _vlosses[_ei] = _vlosses.get(_ei, 0.0) + float(_ls.item())
                        _vn = float(_VX.shape[0])
                        _vlosses = {int(k): float(v) / _vn for k, v in _vlosses.items()}
                        _vdeep = _vlosses.get(max(_vlosses), float("nan"))
                        return float(_vdeep), {"_all_exit_losses": _vlosses}
                except Exception as _vfe:
                    print(f"[VU-FAST] fast path failed ({_vfe}) -> falling through to full eval")

            net_cfg  = self.ckp.config.models.net
            arch_fn  = get_func_from_config(net_cfg)

            from omegaconf import OmegaConf, DictConfig
            if isinstance(net_cfg.args, DictConfig):
                net_args = OmegaConf.to_container(net_cfg.args, resolve=True)
            else:
                net_args = deepcopy(dict(net_cfg.args))

            probe = arch_fn(device="cpu", **deepcopy(net_cfg.args))
            try:
                full_depth = sum(len(s) for s in getattr(probe, "layers", []))
                last_block = full_depth - 1 if full_depth and full_depth > 0 else None
            except Exception:
                full_depth = None
                last_block = None
            if last_block is None:
                try:
                    vals = [int(x) for x in getattr(probe, "blks_to_exit", []) if int(x) >= 0]
                    last_block = max(vals) if vals else 0
                except Exception:
                    last_block = 0

            if exit_i is None:
                try:
                    exit_i = len(getattr(probe, "blks_to_exit")) - 1
                except Exception:
                    exit_i = 0
            if blk_to_exit is None:
                try:
                    blk_to_exit = int(getattr(probe, "blks_to_exit")[exit_i])
                except Exception:
                    blk_to_exit = last_block
            if int(blk_to_exit) < 0:
                blk_to_exit = int(last_block)

            if width_scale_override is not None:
                width_scale = float(width_scale_override)
            else:
                try:
                    width_scale = float(self.ckp.config.app.args.width_scaling[exit_i])
                except Exception:
                    width_scale = 1.0


            if blks_to_exit is not None:
                bte = list(blks_to_exit)[: exit_i + 1]
                bte = [int(last_block) if int(x) < 0 else int(x) for x in bte]
                net_args["blks_to_exit"] = bte
                blk_to_exit = int(bte[-1])
            else:
                if "blks_to_exit" in net_args and net_args["blks_to_exit"] is not None:
                    bte = list(net_args["blks_to_exit"])[: exit_i + 1]
                    bte = [int(last_block) if int(x) < 0 else int(x) for x in bte]
                    net_args["blks_to_exit"] = bte
                    if bte:
                        blk_to_exit = int(bte[-1])

            if "ee_layer_locations" in net_args and isinstance(net_args.get("ee_layer_locations"), (list, tuple)):
                net_args["ee_layer_locations"] = list(net_args["ee_layer_locations"])[: exit_i + 1]

            net_args["depth"]          = int(blk_to_exit) + 1
            net_args["no_of_exits"]    = exit_i + 1
            net_args["last_exit_only"] = False

            snip_mask = None
            if is_snip_exit:
                snip_mask = getattr(self.ckp, '_snip_masks_by_exit', {}).get(exit_i, None)
                if not isinstance(snip_mask, dict) or not snip_mask:
                    snip_mask = None

                if snip_mask is None:
                    snip_mask = getattr(self.ckp, '_snip_mask_cache', {}).get(exit_i, None)
                    if isinstance(snip_mask, dict) and snip_mask:
                        print(f"[EVAL]exit {exit_i}: Mask found in _snip_mask_cache (backup)")
                    else:
                        snip_mask = None

                if snip_mask is None:
                    try:
                        _cfg_w = float(self.ckp.config.app.args.width_scaling[exit_i])
                    except Exception:
                        _cfg_w = 1.0
                    if _cfg_w >= 0.999:
                        print(f"[EVAL]exit {exit_i}: width=1.0 full tier -> SNIP no-op (no mask needed)")
                    else:
                        print(f"[EVAL]exit {exit_i}: WARNING - No SNIP mask found! "
                              f"_snip_masks_by_exit keys={list(getattr(self.ckp, '_snip_masks_by_exit', {}).keys())}, "
                              f"_snip_mask_cache keys={list(getattr(self.ckp, '_snip_mask_cache', {}).keys())}")
                else:
                    conv1_ch = len(snip_mask.get('conv1', [])) if 'conv1' in snip_mask else '?'
                    print(f"[EVAL]exit {exit_i}: SNIP mask found with {len(snip_mask)} layers, conv1={conv1_ch}ch")

            _gb_eval = (__import__("os").environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") == "1")
            _gb_on = (__import__("os").environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0")
            _prefix_on = (__import__("os").environ.get("SNOWFL_SNIP_LAYERWISE_PREFIX", "0") != "0")
            _vit_snip_on = (__import__("os").environ.get("SNOWFL_VIT_SNIP", "0") == "1")
            try:
                _mask_is_scattered = any(
                    bool(_sel) and (sorted(int(i) for i in _sel) != list(range(len(_sel))))
                    for _sel in (snip_mask.values() if isinstance(snip_mask, dict) else [])
                )
            except Exception:
                _mask_is_scattered = bool(snip_mask)
            _snip_nonuniform = bool(
                is_snip_exit and snip_mask and float(width_scale) < 0.999
                and (_gb_on or _mask_is_scattered or _vit_snip_on)
            )
            net_args["width_scale"] = 1.0 if _snip_nonuniform else float(width_scale)

            if is_snip_exit and not snip_mask:
                try:
                    _cfg_w2 = float(self.ckp.config.app.args.width_scaling[exit_i])
                except Exception:
                    _cfg_w2 = 1.0
                _snip_desc = "SNIP exit @width=1.0 (full, no pruning)" if _cfg_w2 >= 0.999 else "SNIP exit (mask MISSING)"
            elif is_snip_exit:
                _snip_desc = "SNIP exit (mask found)"
            else:
                _snip_desc = "non-SNIP"
            print(
                f"[EVAL]exit {exit_i}: {_snip_desc}, "
                f"Building model with width_scale={net_args.get('width_scale')}, depth={net_args.get('depth')}"
            )

            model = arch_fn(device=device, **net_args).eval()

            _vit_pruned = False

            if _snip_nonuniform:
                try:
                    from src.models.vit_prune_utils import model_is_vit_blocks
                    _is_vit_eval = model_is_vit_blocks(model)
                except Exception:
                    _is_vit_eval = False
                _is_gru_eval = hasattr(model, "gru_layers")
                try:
                    if _is_gru_eval and not _is_vit_eval:
                        import torch as _t_gru
                        from src.models.gru_prune_utils import hard_prune_gru_layers as _hpg_eval
                        _mask = snip_mask if isinstance(snip_mask, dict) else {}
                        _n = len(model.gru_layers)
                        _keep = []
                        for _k in range(_n):
                            _H = int(model.gru_layers[_k].hidden_size)
                            _idx = _mask.get(f"gru_layers.{_k}")
                            _keep.append(_t_gru.arange(_H, dtype=_t_gru.long) if not _idx
                                         else _t_gru.tensor(sorted(int(i) for i in _idx), dtype=_t_gru.long))
                        model = _hpg_eval(model.cpu(), _keep, adjust_exit_heads=True).to(device).eval()
                        _vit_pruned = True
                        print(f"[EVAL][GLOBAL-BUDGET][GRU] exit={exit_i}: built full -> "
                              f"hard_prune_gru_layers(mask) == client geometry; "
                              f"hidden={[int(g.hidden_size) for g in model.gru_layers]}")
                    elif _is_vit_eval:
                        from src.models.vit_prune_utils import hard_prune_vit as _hpv_eval
                        model = _hpv_eval(model.cpu(), snip_mask).to(device).eval()
                        _vit_pruned = True
                        print(f"[EVAL][GLOBAL-BUDGET][ViT] exit={exit_i}: built full -> "
                              f"hard_prune_vit(mask) == client geometry; "
                              f"block0 attn.q.out={int(model.blocks[0].attn.q.out_features)} "
                              f"mlp.fc1.out={int(model.blocks[0].mlp.fc1.out_features)}")
                    else:
                        from src.models.snip_utils import hard_prune_resnet as _hpr_eval
                        model = _hpr_eval(model, snip_mask, width_scale=float(width_scale)).to(device).eval()
                        print(f"[EVAL][GLOBAL-BUDGET] exit={exit_i}: built full -> hard_prune(mask) == "
                              f"client geometry; conv1={int(model.conv1.out_channels)}ch")
                        try:
                            _gb_mods = dict(model.named_modules())
                            _gb_convs = [
                                _n for _n, _m in _gb_mods.items()
                                if hasattr(_m, "out_channels")
                                and (_n.endswith("conv1") or _n.endswith("conv2") or _n == "conv1")
                                and not _n.startswith("exit_heads.")
                            ]
                            _gb_net = {
                                _n: int(_gb_mods[_n].out_channels) for _n in sorted(_gb_convs)
                            }
                            _gb_msk = {
                                _n: (len(snip_mask[_n]) if isinstance(snip_mask, dict)
                                     and snip_mask.get(_n) else -1)
                                for _n in sorted(_gb_convs)
                            }
                            print(f"[EVAL-APPLY][GB] exit={exit_i} eval-net per-layer keep: "
                                  + ", ".join(f"{_n}={_v}" for _n, _v in list(_gb_net.items())[:12]))
                            print(f"[EVAL-APPLY][GB] exit={exit_i} MASK keep-count: "
                                  + ", ".join(f"{_n}={_gb_msk[_n]}" for _n in list(_gb_net.keys())[:12]))
                            _gb_div = [
                                f"{_n}: eval-net={_gb_net[_n]} mask={_gb_msk[_n]}"
                                for _n in _gb_net
                                if _gb_msk[_n] >= 0 and _gb_net[_n] != _gb_msk[_n]
                            ]
                            if _gb_div:
                                print(f"[EVAL-APPLY][GB][DIVERGE] exit={exit_i}: "
                                      f"{len(_gb_div)} layer(s) eval-net out_channels != mask keep "
                                      f"-> GEOMETRY DIVERGENCE (eval != client/train). First: "
                                      f"{_gb_div[:8]}")
                        except Exception as _gbtr:
                            print(f"[EVAL-APPLY][GB] exit={exit_i} trace failed: {_gbtr}")
                except Exception as _gb_err:
                    import traceback as _gbtb
                    print(f"[EVAL][GLOBAL-BUDGET][FATAL] exit={exit_i}: hard_prune(mask) FAILED -> "
                          f"RAISING (a swallowed failure here evals a FULL-width net + prefix-loads "
                          f"the narrow source into WRONG channels = silent below-chance): {_gb_err}")
                    _gbtb.print_exc()
                    raise

            try:
                conv1_shape = model.conv1.weight.shape
                print(f"[EVAL]exit {exit_i}: Built model has {len(list(model.state_dict().keys()))} keys, conv1.weight shape={conv1_shape}")
            except:
                print(f"[EVAL]exit {exit_i}: Built model has {len(list(model.state_dict().keys()))} keys")

            try:
                static_bn = bool(getattr(self.ckp.config.app.args, "static_bn", True))
            except Exception:
                static_bn = True

            _bn_server_recal = (__import__("os").environ.get("SNOWFL_BN_SERVER_RECAL", "0") == "1")
            _bn_tier_batchstat = (
                str(__import__("os").environ.get("SNOWFL_BN_MODE", "")).strip().lower()
                == "tier_batchstat"
            )
            _bn_eval_use_running = (
                (not static_bn)
                and __import__("os").environ.get("SNOWFL_SNIP_BN_EVAL_USE_RUNNING", "0") == "1"
            )
            _force_batch_bn = (
                (not static_bn)
                and (not _bn_server_recal)
                and (not _bn_tier_batchstat)
                and (not _bn_eval_use_running)
            )

            if (not static_bn) and _bn_server_recal \
                    and __import__("os").environ.get("SNOWFL_BN_DEEPEST_BATCHSTAT", "0") == "1" \
                    and exit_i is not None:
                try:
                    _ws = getattr(self, "width_scaling", None)
                    _nexits = int(getattr(self, "no_of_exits", 0) or 0)
                    _is_full_width = False
                    if width_scale_override is not None:
                        _is_full_width = float(width_scale_override) >= 0.999
                    elif _ws and exit_i < len(_ws):
                        _is_full_width = float(_ws[exit_i]) >= 0.999
                    _is_deepest = (_nexits > 0 and int(exit_i) == _nexits - 1)
                    if _is_full_width or _is_deepest:
                        _force_batch_bn = True
                        print(f"[BN][CARVE-OUT] deepest exit {exit_i} -> batch-stat "
                              f"(server-recal kept on narrow tiers)")
                except Exception:
                    pass

            if _bn_tier_batchstat and (not _force_batch_bn) and exit_i is not None:
                try:
                    _ws = getattr(self, "width_scaling", None)
                    _nexits = int(getattr(self, "no_of_exits", 0) or 0)
                    _is_full_width = False
                    if width_scale_override is not None:
                        _is_full_width = float(width_scale_override) >= 0.999
                    elif _ws and exit_i < len(_ws):
                        _is_full_width = float(_ws[exit_i]) >= 0.999
                    _is_deepest = (_nexits > 0 and int(exit_i) == _nexits - 1)
                    if _is_full_width or _is_deepest:
                        _force_batch_bn = True
                        print(f"[BN][tier_batchstat]deepest/full exit {exit_i} -> "
                              f"batch-stat (never flip head BN to track)")
                except Exception:
                    pass

            _bn_tier_safe = (
                __import__("os").environ.get("SNOWFL_BN_TIER_SAFE", "1") == "1"
            )
            if _bn_tier_batchstat and _bn_tier_safe and (not _force_batch_bn) and exit_i is not None:
                _force_batch_bn = True
                print(f"[BN][tier_batchstat][TIER-SAFE ACTIVE] exit {exit_i} -> batch-stat "
                      f"(all tiers own-batch-stat; no server val-population injection)")

            _server_bn_for_exit = False
            if not static_bn and not _force_batch_bn and exit_i is not None:
                try:
                    _strat = getattr(self, "_bound_strategy", None)
                    _cbe = getattr(_strat, "_calibrated_bn_by_exit", None)
                    _entry = _cbe.get(exit_i) if isinstance(_cbe, dict) else None
                    _server_bn_for_exit = bool(_entry)
                except Exception:
                    _server_bn_for_exit = False

            if exit_i is not None:
                if static_bn or _force_batch_bn:
                    _bn_path = "batch-stat"
                elif _server_bn_for_exit:
                    _bn_path = "server-inject"
                else:
                    _bn_path = "batch-stat"
                print(f"[BN-PATH] exit={exit_i} mode={_bn_path}")

            if static_bn or _force_batch_bn:
                from src.models.model_utils import disable_bn_tracking
                disable_bn_tracking(model)
            elif _bn_eval_use_running:
                import torch as _torch_bn
                _n_trunk_track = 0
                for _name_e, _m_e in model.named_modules():
                    if isinstance(_m_e, _torch_bn.nn.modules.batchnorm._BatchNorm):
                        if _name_e.startswith("exit_heads."):
                            _m_e.track_running_stats = False
                            continue
                        _m_e.track_running_stats = True
                        _n_trunk_track += 1
                print(f"[BN][USE-RUNNING] exit={exit_i} trunk BN honour loaded running "
                      f"stats ({_n_trunk_track} tracked); head BN kept batch-stat")
            elif _server_bn_for_exit:
                import os as _os_bn_mode_eval
                _tier_batchstat_eval = (
                    str(_os_bn_mode_eval.environ.get("SNOWFL_BN_MODE", "")).strip().lower()
                    == "tier_batchstat"
                )
                _this_head_pref = f"exit_heads.{exit_i}." if exit_i is not None else None
                _injectable_head_bn = set()
                if _tier_batchstat_eval and _this_head_pref is not None:
                    try:
                        _strat_b = getattr(self, "_bound_strategy", None)
                        _cbe_b = getattr(_strat_b, "_calibrated_bn_by_exit", None)
                        _head_stats_b = _cbe_b.get(exit_i) if isinstance(_cbe_b, dict) else None
                        if isinstance(_head_stats_b, dict) and _head_stats_b:
                            _msd_b = model.state_dict()
                            for _hk_b, _hv_b in _head_stats_b.items():
                                if not _hk_b.startswith(_this_head_pref):
                                    continue
                                if not _hk_b.endswith("running_mean"):
                                    continue
                                if _hk_b not in _msd_b:
                                    continue
                                _hvt_b = _hv_b if torch.is_tensor(_hv_b) else torch.as_tensor(_hv_b)
                                if tuple(_hvt_b.shape) == tuple(_msd_b[_hk_b].shape):
                                    _injectable_head_bn.add(_hk_b[: -len("running_mean")])
                    except Exception:
                        _injectable_head_bn = set()
                for _name, _m in model.named_modules():
                    if isinstance(_m, torch.nn.modules.batchnorm._BatchNorm):
                        if _name.startswith("exit_heads."):
                            _is_this_head = bool(
                                _tier_batchstat_eval
                                and (_name + ".") in _injectable_head_bn
                                and _this_head_pref is not None
                                and _name.startswith(_this_head_pref)
                            )
                            if not _is_this_head:
                                _m.track_running_stats = False
                                continue
                        _nf = int(_m.num_features)
                        _m.track_running_stats = True
                        if getattr(_m, "running_mean", None) is None:
                            _m.register_buffer("running_mean", torch.zeros(_nf, device=device))
                        if getattr(_m, "running_var", None) is None:
                            _m.register_buffer("running_var", torch.ones(_nf, device=device))
                        if getattr(_m, "num_batches_tracked", None) is None:
                            _m.register_buffer("num_batches_tracked",
                                               torch.tensor(1, dtype=torch.long, device=device))
                        else:
                            _m.num_batches_tracked.fill_(1)

            if local_keys is None:
                train_keys_all = list(model.trainable_state_dict_keys)
                full_keys_all  = list(model.state_dict().keys())
                head_pref = f"exit_heads.{exit_i}."
                _tm_pref_e = f"tier_mod.{exit_i}."
                def _prog_ok(k: str) -> bool:
                    if k.startswith("tier_mod."):
                        return k.startswith(_tm_pref_e)
                    return (not k.startswith("exit_heads.")) or k.startswith(head_pref)
                progressive_train_keys = [k for k in train_keys_all if _prog_ok(k)]
                progressive_full_keys  = [k for k in full_keys_all  if _prog_ok(k)]

                if len(weights) == len(progressive_train_keys):
                    progressive_keys = progressive_train_keys
                elif len(weights) == len(progressive_full_keys):
                    progressive_keys = progressive_full_keys
                else:
                    progressive_keys = progressive_train_keys
            else:
                progressive_keys = list(local_keys)

            sd = model.state_dict()

            def _to_tensor(x):
                if torch.is_tensor(x):
                    return x.detach()
                return torch.from_numpy(np.asarray(x))

            def _fit_shape(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
                src = src.to(device=tgt.device, dtype=tgt.dtype, non_blocking=True)
                if list(src.shape) == list(tgt.shape):
                    return src
                slices = [slice(0, min(s, t)) for s, t in zip(src.shape, tgt.shape)]
                out = torch.zeros_like(tgt)
                out[tuple(slices)] = src[tuple(slices)]
                return out

            _d4_trunk_mismatch = []
            for k, w in zip(progressive_keys, weights):
                if k not in sd:
                    continue
                _src_t = _to_tensor(w)
                if _snip_nonuniform and list(_src_t.shape) != list(sd[k].shape):
                    if not (k.startswith("exit_heads.") or ".fc." in k):
                        _d4_trunk_mismatch.append(f"{k}: src={list(_src_t.shape)} model={list(sd[k].shape)}")
                if _snip_nonuniform and not (k.startswith("exit_heads.") or ".fc." in k):
                    try:
                        _lyr = k.rsplit(".", 1)[0]
                        _mk = (len(snip_mask[_lyr]) if isinstance(snip_mask, dict)
                               and snip_mask.get(_lyr) else -1)
                        _src_out = list(_src_t.shape)[0] if _src_t.ndim >= 1 else -1
                        _net_out = list(sd[k].shape)[0] if sd[k].ndim >= 1 else -1
                        _diverge = (_src_out != _net_out) or (_mk >= 0 and _net_out != _mk)
                        if _diverge:
                            print(f"[EVAL-APPLY][LOAD][DIVERGE] exit={exit_i} key={k} "
                                  f"src(server)={list(_src_t.shape)} eval-net={list(sd[k].shape)} "
                                  f"mask-keep={_mk} -> server/eval/mask geometry disagree")
                    except Exception:
                        pass
                sd[k] = _fit_shape(_src_t, sd[k])
            if _d4_trunk_mismatch:
                raise RuntimeError(
                    f"[SNIP][D4] eval exit={exit_i}: {len(_d4_trunk_mismatch)} TRUNK key(s) shape-"
                    f"mismatch the mask-built eval net -> _fit_shape would load WRONG channels. "
                    f"Source geometry != mask geometry. First: {_d4_trunk_mismatch[:3]}")

            model.load_state_dict(sd, strict=False)

            if getattr(model, "pertier_ln_mode", "off") != "off":
                _g = int(getattr(model, "tier_id", -1))
                _want = [k for k in progressive_keys if k.startswith(f"tier_mod.{_g}.")]
                _got = [k for k in _want if k in sd]
                _frn = [k for k in progressive_keys
                        if k.startswith("tier_mod.") and not k.startswith(f"tier_mod.{_g}.")]
                _exp = len([k for k in model.state_dict() if k.startswith(f"tier_mod.{_g}.")])
                if _g != exit_i or _exp == 0 or len(_want) != _exp or len(_got) != _exp or _frn:
                    raise RuntimeError(
                        f"[PERTIER-LN][EVAL] exit={exit_i}: model.tier_id={_g}, "
                        f"tier_mod keys sent={len(_want)} (expect {_exp}) loaded={len(_got)} "
                        f"foreign={len(_frn)} -> strict=False would have run eval on RANDOM-INIT "
                        f"modulation or the WRONG tier's copy.")
                print(f"[PERTIER-LN][EVAL] exit={exit_i} tier_id={_g} loaded {len(_got)}/{_exp} "
                      f"tier_mod tensors (frozen; no TTA, no labels)", flush=True)

            if (not static_bn) and (not _force_batch_bn) and _server_bn_for_exit \
                    and _bn_tier_batchstat and exit_i is not None:
                _head_bn_mismatch = []
                try:
                    _strat = getattr(self, "_bound_strategy", None)
                    _cbe = getattr(_strat, "_calibrated_bn_by_exit", None)
                    _head_stats = _cbe.get(exit_i) if isinstance(_cbe, dict) else None
                    if isinstance(_head_stats, dict) and _head_stats:
                        _head_pref_inj = f"exit_heads.{exit_i}."
                        _msd = model.state_dict()
                        _n_inj = 0
                        for _hk, _hv in _head_stats.items():
                            if not _hk.startswith(_head_pref_inj):
                                continue
                            if not (_hk.endswith("running_mean") or _hk.endswith("running_var")
                                    or _hk.endswith("num_batches_tracked")):
                                continue
                            if _hk not in _msd:
                                continue
                            _hvt = _hv if torch.is_tensor(_hv) else torch.as_tensor(_hv)
                            if tuple(_hvt.shape) != tuple(_msd[_hk].shape):
                                if _hk.endswith("running_mean") or _hk.endswith("running_var"):
                                    _head_bn_mismatch.append(
                                        (_hk, tuple(_hvt.shape), tuple(_msd[_hk].shape)))
                                continue
                            _msd[_hk].copy_(_hvt.to(_msd[_hk].device, dtype=_msd[_hk].dtype))
                            _n_inj += 1
                        if _n_inj:
                            print(f"[BN][tier_batchstat][exit {exit_i}] injected {_n_inj} "
                                  f"server-calibrated head BN running buffers")
                except Exception as _hbe:
                    print(f"[BN][tier_batchstat][exit {exit_i}] head BN inject skipped: {_hbe}")
                if _head_bn_mismatch:
                    raise RuntimeError(
                        f"[BN][tier_batchstat][exit {exit_i}] {len(_head_bn_mismatch)} head BN "
                        f"running buffer(s) shape-mismatch the eval model -> the head was flipped "
                        f"to track but CANNOT be injected (would normalize with (0,1) garbage). "
                        f"Server/eval head geometry disagree. First: {_head_bn_mismatch[:3]}")

            if is_snip_exit and not hasattr(model, "gru_layers"):
                try:
                    w = model.conv1.weight.data
                    nonzero_mask = w.abs() > 1e-8
                    nz_per_ch = nonzero_mask.view(w.shape[0], -1).any(dim=1)
                    print(f"[EVAL][DIAG] exit={exit_i} BEFORE prune: conv1 shape={list(w.shape)}, "
                          f"nonzero_ch={nz_per_ch.sum().item()}/{w.shape[0]}, "
                          f"weight_abs_mean={w.abs().mean():.6f}, weight_abs_max={w.abs().max():.6f}")
                    if snip_mask and 'conv1' in snip_mask:
                        idx = [int(i) for i in snip_mask['conv1'] if 0 <= int(i) < int(w.shape[0])]
                        w_snip = w[idx] if idx else w
                        w_non_snip_idx = [i for i in range(w.shape[0]) if i not in idx]
                        w_non = w[w_non_snip_idx] if w_non_snip_idx else torch.zeros(1, device=w.device)
                        print(f"[EVAL][DIAG] exit={exit_i}   SNIP channels {idx[:5]}...: abs_mean={w_snip.abs().mean():.6f}")
                        print(f"[EVAL][DIAG] exit={exit_i}   non-SNIP channels: abs_mean={w_non.abs().mean():.6f}")
                except Exception as diag_err:
                    print(f"[EVAL][DIAG] exit={exit_i} pre-prune diagnostic failed: {diag_err}")

            data_cfg = self.ckp.config.data
            data_cls = get_func_from_config(data_cfg)
            dataset  = data_cls(self.ckp, **data_cfg.args)

            testloader = dataset.get_dataloader(
                data_pool="server",
                partition=partition,
                batch_size=int(self.ckp.config.app.eval_fn.batch_size),
                augment=False,
                num_workers=(4 if str(device).startswith("cuda") else 0),
            )

            _calib_loader = None
            _calib_source = "none(frozen-BN)"
            try:
                _ds_for_calib = data_cls(self.ckp, **data_cfg.args)
                for _cand_part in ("val", "validation", "server_val", "server"):
                    if str(_cand_part) == str(partition):
                        continue
                    try:
                        _calib_loader = _ds_for_calib.get_dataloader(
                            data_pool="server", partition=_cand_part,
                            batch_size=int(self.ckp.config.app.eval_fn.batch_size),
                            augment=False, num_workers=0,
                        )
                        _calib_source = f"val-partition={_cand_part}"
                        break
                    except Exception:
                        _calib_loader = None
                        continue
            except Exception:
                _calib_loader = None

            if (is_snip_exit and snip_mask is not None and hasattr(model, "gru_layers")
                    and not _vit_pruned and not _snip_nonuniform):
                try:
                    import torch as _torch
                    from src.models.gru_prune_utils import hard_prune_gru_layers
                    _mask = snip_mask if isinstance(snip_mask, dict) else {}
                    n = len(model.gru_layers)
                    if _mask and any(_mask.get(f"gru_layers.{k}") for k in range(n)):
                        keep = []
                        for k in range(n):
                            H = int(model.gru_layers[k].hidden_size)
                            idx = _mask.get(f"gru_layers.{k}")
                            keep.append(_torch.arange(H, dtype=_torch.long) if not idx
                                        else _torch.tensor(sorted(int(i) for i in idx), dtype=_torch.long))
                        model = hard_prune_gru_layers(model, keep, adjust_exit_heads=True)
                        for _k in range(n):
                            _exp = int(keep[_k].numel())
                            _got = int(model.gru_layers[_k].hidden_size)
                            if _got != _exp:
                                print(f"[EVAL][GRU][WARN] exit={exit_i} layer{_k} hidden={_got} "
                                      f"!= mask-kept={_exp} -> eval geometry MISMATCH (possible "
                                      f"full-width inflation)")
                    model.to(device).eval()
                    print(f"[EVAL][GRU] exit={exit_i}: hard_prune_gru_layers done, "
                          f"hidden={[int(g.hidden_size) for g in model.gru_layers]}, "
                          f"params={sum(p.numel() for p in model.parameters())}")
                except Exception as _gru_eval_err:
                    print(f"[EVAL][GRU] exit={exit_i} prune failed: {_gru_eval_err}")
                    import traceback; traceback.print_exc()

            if (not _vit_pruned) and is_snip_exit and snip_mask is not None and not hasattr(model, "gru_layers"):
                try:
                    from src.models.vit_prune_utils import model_is_vit_blocks
                    if model_is_vit_blocks(model):
                        from src.models.vit_prune_utils import hard_prune_vit
                        model = hard_prune_vit(model.cpu(), snip_mask).to(device).eval()
                        _vit_pruned = True
                        try:
                            print(f"[EVAL][SNIP][ViT] exit={exit_i}: hard_prune_vit applied! "
                                  f"block0 attn.q.out={model.blocks[0].attn.q.out_features} "
                                  f"mlp.fc1.out={model.blocks[0].mlp.fc1.out_features}")
                        except Exception:
                            print(f"[EVAL][SNIP][ViT] exit={exit_i}: hard_prune_vit applied!")
                except Exception as _vit_err:
                    print(f"[EVAL][SNIP][ViT] exit={exit_i}: hard_prune_vit FAILED: {_vit_err}")

            _os_e = __import__("os")
            _eval_no_hp = (_os_e.environ.get("SNOWFL_EVAL_NO_HARDPRUNE", "1") != "0")
            if _snip_nonuniform and is_snip_exit and snip_mask is not None and not hasattr(model, "gru_layers"):
                print(f"[EVAL-APPLY][GB] exit={exit_i} NO-HARDPRUNE/structural-prefix path "
                      f"SUPPRESSED (mask-built geometry already applied; cannot run for "
                      f"_snip_nonuniform)")
            if _eval_no_hp and is_snip_exit and snip_mask is not None and not hasattr(model, "gru_layers") and not _vit_pruned and not _snip_nonuniform:
                try:
                    _is_prefix_mask = all(
                        (not _sel) or (list(int(i) for i in _sel) == list(range(len(_sel))))
                        for _sel in snip_mask.values()
                    )
                except Exception:
                    _is_prefix_mask = False
                if not _is_prefix_mask:
                    _eval_no_hp = False
                    print(f"[EVAL][NO-HARDPRUNE][GUARD] exit={exit_i}: SNOWFL_EVAL_NO_HARDPRUNE set "
                          f"but THIS exit's SNIP mask is SCATTERED (non-prefix) -> FORCING eval "
                          f"hard_prune ON (skipping would eval the WRONG channels -> ~chance). "
                          f"Set SNOWFL_SNIP_LAYERWISE_PREFIX=1 for the prefix recipe.")
            if _eval_no_hp and is_snip_exit and snip_mask is not None and not hasattr(model, "gru_layers") and not _vit_pruned and not _snip_nonuniform:
                print(f"[EVAL][NO-HARDPRUNE] exit={exit_i}: SKIP eval hard_prune; eval structural "
                      f"width_scale net + prefix-load (== client build-once geometry).")
            if is_snip_exit and snip_mask is not None and not hasattr(model, "gru_layers") and not _vit_pruned and not _eval_no_hp and not _snip_nonuniform:
                try:
                    from src.models.snip_utils import hard_prune_resnet
                    model.to(device)
                    _patch_batch = None
                    if _calib_loader is not None:
                        try:
                            _patch_batch = next(iter(_calib_loader))[0][:64].to('cpu')
                        except Exception:
                            _patch_batch = None
                    print(f"[exit {exit_i}] BN recal source: {_calib_source}")
                    model = hard_prune_resnet(
                        model, snip_mask,
                        patch_sample=_patch_batch,
                        patch_loader=_calib_loader,
                        width_scale=(float(width_scale) if width_scale is not None else None),
                    )
                    model.to(device)
                    _pruned_params = sum(p.numel() for p in model.parameters())
                    print(f"[EVAL]exit={exit_i}: hard_prune done, "
                          f"params={_pruned_params}, "
                          f"conv1={list(model.conv1.weight.shape)}")

                    try:
                        _weight_dict = dict(zip(progressive_keys, weights))
                        sd_post = model.state_dict()
                        _reloaded = 0
                        _reloaded_keys = set()
                        _mismatched = []
                        _mismatched_keys = set()
                        _be2_sliced_keys = []
                        _be3_indexed = []
                        _be3_method_count = {}
                        _exit_stage_idx = getattr(model, "_exit_stage_idx", None)
                        _snip_key_index_map = getattr(model, "_snip_key_index_map", None) or {}
                        _tap_idx = None
                        if isinstance(_exit_stage_idx, dict):
                            _tap_idx = _exit_stage_idx.get(int(exit_i))
                        for _fk, _fv in sd_post.items():
                            if _fk not in _weight_dict:
                                continue
                            _src = _to_tensor(_weight_dict[_fk])
                            if list(_src.shape) == list(_fv.shape):
                                sd_post[_fk] = _src.to(device=_fv.device, dtype=_fv.dtype)
                                _reloaded += 1
                                _reloaded_keys.add(_fk)
                                continue

                            _entry = _snip_key_index_map.get(_fk)
                            if _entry is not None and _entry.get("kind") != "scalar":
                                _sliced, _method, _warn = _try_index_reload_pruned_trunk_key(
                                    _fk, _src, _fv, _entry, context="eval-reload-index",
                                )
                                if _sliced is not None:
                                    sd_post[_fk] = _sliced.to(device=_fv.device, dtype=_fv.dtype)
                                    _reloaded += 1
                                    _reloaded_keys.add(_fk)
                                    _be3_indexed.append(f"{_fk}[{_method}]")
                                    _be3_method_count[_method] = _be3_method_count.get(_method, 0) + 1
                                    continue

                            _sliced, _method, _warn = _try_slice_reload_pruned_head_weight(
                                _fk, _src, _fv, exit_i,
                                context="eval-reload-stage", snip_mask=_tap_idx,
                            )
                            if _sliced is not None:
                                sd_post[_fk] = _sliced.to(device=_fv.device, dtype=_fv.dtype)
                                _reloaded += 1
                                _reloaded_keys.add(_fk)
                                _be2_sliced_keys.append(
                                    f"{_fk}: src={list(_src.shape)} -> "
                                    f"tgt={list(_fv.shape)} [{_method}]"
                                    + (f" tap_len={len(_tap_idx)}" if _tap_idx is not None else "")
                                )
                            elif (_fk.startswith("exit_heads.")
                                  and _src.ndim == _fv.ndim
                                  and all(int(t) <= int(s) for s, t in zip(_src.shape, _fv.shape))):
                                _sl = tuple(slice(0, int(t)) for t in _fv.shape)
                                sd_post[_fk] = _src[_sl].contiguous().to(device=_fv.device, dtype=_fv.dtype)
                                _reloaded += 1
                                _reloaded_keys.add(_fk)
                                _be2_sliced_keys.append(
                                    f"{_fk}: src={list(_src.shape)} -> tgt={list(_fv.shape)} [head-prefix-slice]"
                                )
                            else:
                                _mismatched.append(f"{_fk}: src={list(_src.shape)} model={list(_fv.shape)}")
                                _mismatched_keys.add(_fk)
                        model.load_state_dict(sd_post, strict=False)
                        if _be3_indexed:
                            print(f"[exit {exit_i}] index-reloaded {len(_be3_indexed)} "
                                  f"trunk keys; method-counts={_be3_method_count}")
                        if _mismatched:
                            _bb_um = [m for m in _mismatched if not ('exit_heads' in m or 'fc' in m)]
                            _eh_um = [m for m in _mismatched if ('exit_heads' in m or 'fc' in m)]
                            if _bb_um:
                                print(f"[exit {exit_i}][UNRESOLVED] {len(_bb_um)} trunk keys "
                                      f"NOT reloaded - listing first 4: {_bb_um[:4]}")
                                raise RuntimeError(
                                    f"[SNIP][S1] eval exit={exit_i}: {len(_bb_um)} TRUNK keys not "
                                    f"reloaded (index OOR / shape mismatch) -> eval would read RANDOM "
                                    f"trunk weights = silent below-chance. First: {_bb_um[:4]}")
                            if _eh_um:
                                print(f"[exit {exit_i}][UNRESOLVED] {len(_eh_um)} exit-head "
                                      f"keys NOT reloaded: {_eh_um[:4]}")
                        _eh_mm = [m for m in _mismatched if 'exit_heads' in m or 'fc' in m]
                        _bb_mm_count = len(_mismatched) - len(_eh_mm)
                        print(f"[EVAL]exit={exit_i}: Reloaded {_reloaded}, "
                              f"backbone_mismatched={_bb_mm_count}, "
                              f"exit_head_mismatched={_eh_mm}")
                        if _be2_sliced_keys:
                            _method_tags = sorted(
                                {s.split("[", 1)[1].split("]", 1)[0] for s in _be2_sliced_keys}
                            )
                            print(f"[exit {exit_i}] sliced {len(_be2_sliced_keys)} "
                                  f"shape-mismatched head conv key(s); methods={_method_tags}; "
                                  f"details={_be2_sliced_keys[:6]}")
                            if any("NO_SNIP_TAP" in m for m in _method_tags):
                                print(f"[exit {exit_i}][WARN] NO_SNIP_TAP fallback used - "
                                      f"model._exit_stage_idx missing for this exit.")

                        _validate_pruned_head_reload(
                            pruned_model_keys=list(sd_post.keys()),
                            source_keys=set(_weight_dict.keys()),
                            loaded_keys=_reloaded_keys,
                            mismatched_keys=_mismatched_keys,
                            exit_i=exit_i,
                            context="hard-prune-head-reload",
                        )
                    except RuntimeError:
                        raise
                    except Exception as _fc_err:
                        import traceback
                        print(f"[EVAL]exit={exit_i}: reload failed: {_fc_err}")
                        traceback.print_exc()

                except Exception as hp_err:
                    import traceback as _tbhp
                    print(f"[EVAL]exit={exit_i}: hard_prune FAILED: {hp_err}")
                    _tbhp.print_exc()

            _bn_mode = os.environ.get("SNOWFL_EVAL_BN_MODE", "val").strip().lower()
            try:
                _bn_req = int(getattr(self.ckp.config.server.strategy.args,
                                      "bn_calib_batches", 320))
            except Exception:
                _bn_req = 320
            _bn_recal_loader = _calib_loader
            _bn_recal_src = _calib_source
            if _bn_mode == "test":
                _bn_recal_loader = testloader
                _bn_recal_src = f"TEST-partition={partition}(DIAGNOSTIC-LEAKY)"
            elif _bn_mode == "frozen":
                _bn_recal_loader = None
                _bn_recal_src = "frozen(forced)"
            elif _server_bn_for_exit:
                _bn_recal_loader = None
                _bn_recal_src = "frozen(server-calibrated-defer)"
            elif _bn_eval_use_running:
                _bn_recal_loader = None
                _bn_recal_src = "frozen(loaded-running-defer)"
            elif static_bn or _force_batch_bn:
                _bn_recal_loader = None
                _bn_recal_src = "batch-stat(static_bn/_force_batch_bn)"
            try:
                if _bn_recal_loader is None:
                    print(f"[exit {exit_i}] BN recal SKIPPED - "
                          f"source={_bn_recal_src} reset_running_stats=False "
                          f"(BN buffers left as loaded/frozen).")
                else:
                    _bn_touched = 0
                    for _bn_name, _bn_mod in model.named_modules():
                        if not isinstance(_bn_mod, torch.nn.modules.batchnorm._BatchNorm):
                            continue
                        if _bn_name.startswith("exit_heads."):
                            continue
                        nf = int(_bn_mod.num_features)
                        _bn_mod.track_running_stats = True
                        if getattr(_bn_mod, 'running_mean', None) is None:
                            _bn_mod.register_buffer('running_mean', torch.zeros(nf, device=device))
                        else:
                            _bn_mod.running_mean = _bn_mod.running_mean.to(device)
                        if getattr(_bn_mod, 'running_var', None) is None:
                            _bn_mod.register_buffer('running_var', torch.ones(nf, device=device))
                        else:
                            _bn_mod.running_var = _bn_mod.running_var.to(device)
                        if not hasattr(_bn_mod, 'num_batches_tracked') or _bn_mod.num_batches_tracked is None:
                            _bn_mod.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))
                        _bn_mod.running_mean.zero_()
                        _bn_mod.running_var.fill_(1.0)
                        _bn_mod.num_batches_tracked.zero_()
                        _bn_mod.momentum = None
                        _bn_touched += 1

                    model.to(device).train()
                    _bn_batches = 0
                    _bn_samples = 0
                    with torch.no_grad():
                        for _bx, _ in _bn_recal_loader:
                            _bx = _bx.to(device, non_blocking=True)
                            _ = model(_bx)
                            _bn_batches += 1
                            _bn_samples += int(_bx.shape[0])
                            if _bn_batches >= _bn_req:
                                break
                    model.eval()
                    print(f"[exit {exit_i}] BN recal done - "
                          f"source={_bn_recal_src} reset_running_stats=True "
                          f"momentum=None(CMA) bn_modules={_bn_touched} "
                          f"batches_requested={_bn_req} batches_consumed={_bn_batches} "
                          f"samples_used={_bn_samples}")
            except Exception as bn_err:
                import traceback as _tbb
                print(f"[exit {exit_i}] BN recal failed: {bn_err}")
                _tbb.print_exc()
            try:
                sd_check = model.state_dict()
                _fc_key = f"exit_heads.{exit_i}.fc.weight"
                _f0_key = f"exit_heads.{exit_i}.features.0.weight"
                if _fc_key in sd_check:
                    _fcw = sd_check[_fc_key]
                    _per_class = _fcw.abs().mean(dim=1)
                    print(f"[DIAG9][exit={exit_i}] FC weight per-class abs_mean={[f'{v:.4f}' for v in _per_class.tolist()]}")
                    print(f"[DIAG9][exit={exit_i}] FC weight: shape={list(_fcw.shape)} overall_abs_mean={_fcw.abs().mean():.6f} std={_fcw.std():.6f}")
                if _f0_key in sd_check:
                    _f0w = sd_check[_f0_key]
                    print(f"[DIAG9][exit={exit_i}] features.0: shape={list(_f0w.shape)} abs_mean={_f0w.abs().mean():.6f} nonzero_frac={(_f0w.abs()>1e-8).float().mean():.4f}")
                if 'conv1.weight' in sd_check:
                    _cw = sd_check['conv1.weight']
                    print(f"[DIAG9][exit={exit_i}] backbone conv1: shape={list(_cw.shape)} abs_mean={_cw.abs().mean():.6f}")
            except Exception as _d9e:
                print(f"[DIAG9] failed: {_d9e}")

            try:
                _tb_iter = iter(testloader)
                _txb, _tyb = next(_tb_iter)
                try: _ddev = next(model.parameters()).device
                except StopIteration: _ddev = device
                _txb = _txb.to(_ddev)
                _tyb = _tyb.to(_ddev)
                model.eval()
                try:
                    _nanp = sum(1 for _, _pp in model.named_parameters() if torch.isnan(_pp).any() or torch.isinf(_pp).any())
                    _maxw = max((float(_pp.abs().max()) for _, _pp in model.named_parameters()), default=0.0)
                    if _nanp > 0 or _maxw > 1e4:
                        print(f"[COLLAPSE-DIAG][exit={exit_i}] UNHEALTHY MODEL nan_inf_params={_nanp} max_abs_w={_maxw:.3g}")
                except Exception: pass
                with torch.no_grad():
                    _tout = model(_txb[:32])
                    if isinstance(_tout, (tuple, list)):
                        _tout = _tout[min(exit_i, len(_tout)-1)]
                    if isinstance(_tout, dict):
                        _tout = _tout.get(exit_i, list(_tout.values())[-1])
                    if _tout.dim() == 3 and _tyb.dim() == 2:
                        _V = _tout.shape[-1]
                        _tout = _tout[:, :-1, :].reshape(-1, _V)
                        _tlab = _tyb[:32, 1:].reshape(-1)
                    else:
                        _tlab = _tyb[:32]
                    _tpred = _tout.argmax(dim=1)
                    _tcorr = (_tpred == _tlab).sum().item()
                    _tconf = torch.softmax(_tout, dim=1)
                    _tmax_conf = _tconf.max(dim=1)[0].mean().item()
                    print(f"[DIAG5][EVAL][exit={exit_i}][FIRST_BATCH] "
                          f"correct={_tcorr}/{_tout.shape[0]} "
                          f"num_classes={_tout.shape[1]} "
                          f"mean_max_conf={_tmax_conf:.4f} "
                          f"logit_abs_mean={_tout.abs().mean():.4f} "
                          f"logit_std={_tout.std():.4f} "
                          f"pred_dist={[int((_tpred == c).sum()) for c in range(min(10, _tout.shape[1]))]}")
                del _tb_iter
            except Exception as _ed5:
                print(f"[DIAG5] error: {_ed5}")

            _bsacc = None
            if partition == "test" and __import__("os").environ.get("SNOWFL_EVAL_BSACC", "0") == "1":
                try:
                    with torch.inference_mode():
                        _bs_res = ree_early_exit_test(
                            model,
                            max_early_exit_layer=exit_i,
                            testloader=testloader,
                            device=str(device),
                            ensemble=False,
                        )
                    _bs_keys = sorted(k for k in _bs_res.keys() if isinstance(k, int))
                    if exit_i in _bs_res:
                        _bs_use = exit_i
                    else:
                        _bs_le = [k for k in _bs_keys if k <= exit_i]
                        _bs_use = (_bs_le[-1] if _bs_le else _bs_keys[-1])
                    _bsacc = float(_bs_res[_bs_use]["accuracy"]) * 100.0
                except Exception as _bs_e:
                    print(f"[EVAL][BSACC][exit={exit_i}] failed ({_bs_e})")
                    _bsacc = None

            _perwidth_sbn = (__import__("os").environ.get("SNOWFL_PERWIDTH_SBN", "0") == "1")
            _sbn_pop = (__import__("os").environ.get("SNOWFL_EVAL_SBN_POP", "0") == "1") or _perwidth_sbn
            _sbn_src = __import__("os").environ.get("SNOWFL_EVAL_SBN_POP_SRC", "val")
            _sbn_loader = (_calib_loader if (_sbn_src == "val" and _calib_loader is not None)
                           else (testloader if _sbn_src == "test" else None))
            _sbn_narrow_only = (__import__("os").environ.get("SNOWFL_EVAL_SBN_POP_NARROW", "0") == "1") \
                or (__import__("os").environ.get("SNOWFL_PERWIDTH_SBN_NARROW", "0") == "1")
            _sbn_width_ok = (float(width_scale) < 0.999) if _sbn_narrow_only else True
            if _sbn_pop and _sbn_width_ok and (static_bn or _force_batch_bn) and _sbn_loader is not None:
                try:
                    _sbn_used = ("val/calib(_calib_loader)" if _sbn_loader is _calib_loader
                                 else "TEST(LEAKY-diag)")
                    _trunk_bns = []
                    for _bn_name, _bn_m in model.named_modules():
                        if isinstance(_bn_m, torch.nn.modules.batchnorm._BatchNorm):
                            if _bn_name.startswith("exit_heads.") and \
                               __import__("os").environ.get("SNOWFL_SBN_INCLUDE_HEADS", "0") != "1":
                                continue
                            _nf_bn = int(_bn_m.num_features)
                            if getattr(_bn_m, "running_mean", None) is None:
                                _bn_m.register_buffer("running_mean", torch.zeros(_nf_bn, device=device))
                            if getattr(_bn_m, "running_var", None) is None:
                                _bn_m.register_buffer("running_var", torch.ones(_nf_bn, device=device))
                            if getattr(_bn_m, "num_batches_tracked", None) is None:
                                _bn_m.register_buffer("num_batches_tracked",
                                                      torch.tensor(0, dtype=torch.long, device=device))
                            _bn_m.reset_running_stats()
                            _bn_m.track_running_stats = True
                            _bn_m.momentum = None
                            _trunk_bns.append(_bn_m)
                    if _trunk_bns:
                        model.train()
                        with torch.no_grad():
                            for _cb_imgs, _cb_lbls in _sbn_loader:
                                _cb_imgs = _cb_imgs.to(device)
                                if _cb_imgs.size(1) == 1:
                                    _cb_imgs = _cb_imgs.expand(-1, 3, _cb_imgs.shape[2], _cb_imgs.shape[3])
                                model(_cb_imgs)
                        _nb_min = min(int(getattr(_m, "num_batches_tracked", 0)) for _m in _trunk_bns)
                        if _nb_min <= 0:
                            raise RuntimeError(f"SBN-POP calib pass consumed 0 batches (num_batches_tracked={_nb_min})")
                        for _bn_m in _trunk_bns:
                            _bn_m.track_running_stats = True
                        model.eval()
                        print(f"[EVAL][SBN-POP][exit={exit_i}] populated population BN over {_sbn_used} "
                              f"[perwidth_sbn={_perwidth_sbn}] "
                              f"({len(_trunk_bns)} trunk BN layers) -> deterministic eval (src={_sbn_src})")
                except Exception as _sbn_e:
                    print(f"[EVAL][SBN-POP][exit={exit_i}] failed ({_sbn_e}) -> fall back to batch-stat eval")
                    model.eval()
            elif _sbn_pop and (not _sbn_width_ok) and (static_bn or _force_batch_bn):
                print(f"[EVAL][SBN-POP][exit={exit_i}] SKIPPED (NARROW-ONLY): "
                      f"width={float(width_scale):.3f}>=0.999 -> deepest/full exit kept on "
                      f"native batch-stat BN (SNOWFL_EVAL_SBN_POP_NARROW=1)")
            elif _sbn_pop and (static_bn or _force_batch_bn):
                print(f"[EVAL][SBN-POP][exit={exit_i}] SKIPPED: no leak-free source "
                      f"(src={_sbn_src}, calib_loader={_calib_loader is not None}) -> "
                      f"native batch-stat eval (NO test-set leak)")

            try:
                import os as _os_ln
                if (_os_ln.environ.get("SNOWFL_VIT_LN_RECAL", "0") == "1"
                        and _calib_loader is not None):
                    from src.models.vit_prune_utils import model_is_vit_blocks
                    if model_is_vit_blocks(model):
                        from src.models.ln_recal import recalibrate_ln_affine
                        model = recalibrate_ln_affine(
                            model, _calib_loader, device=str(device),
                            num_batches=int(_os_ln.environ.get("SNOWFL_VIT_LN_RECAL_BATCHES", "20")),
                            lr=float(_os_ln.environ.get("SNOWFL_VIT_LN_RECAL_LR", "0.005")),
                            exit_idx=exit_i, log_prefix=f"[EVAL][LN-RECAL][exit={exit_i}] ")
            except Exception as _ln_e:
                print(f"[EVAL][LN-RECAL][exit={exit_i}] failed ({_ln_e}) -> eval without LN-recal")

            with torch.inference_mode():
                results = ree_early_exit_test(
                    model,
                    max_early_exit_layer=exit_i,
                    testloader=testloader,
                    device=str(device),
                    ensemble=False,
                )

            int_keys = sorted(k for k in results.keys() if isinstance(k, int))
            if exit_i in results:
                use_key = exit_i
            else:
                not_greater = [k for k in int_keys if k <= exit_i]
                use_key = (not_greater[-1] if not_greater else int_keys[-1])

            out  = results[use_key]
            loss = float(out["loss"])
            acc  = float(out["accuracy"]) * 100.0

            metrics = {
                f"centralized_{partition}_exit{exit_i}_loss": loss,
                f"centralized_{partition}_exit{exit_i}_acc":  acc,
            }
            if _bsacc is not None:
                metrics[f"centralized_{partition}_exit{exit_i}_bsacc"] = _bsacc
                print(f"[EVAL][{partition}][BSACC] exit={exit_i} batch-stat acc={_bsacc:.2f} calibrated acc={acc:.2f}")

            print(
                f"[EVAL][{partition}] exit={exit_i} (used={use_key}) "
                f"depth={int(blk_to_exit)+1} width_scale={width_scale:.3f} "
                f"payload_len={len(weights)} prog_keys={len(progressive_keys)} dev={device} -> "
                f"loss={loss:.4f} acc={acc:.2f}"
            )

            if partition == "val":
                try:
                    metrics["_all_exit_losses"] = {int(k): float(results[k]["loss"]) for k in int_keys}
                except Exception:
                    pass

            if _vu_fast and getattr(self, "_vu_model", None) is None:
                try:
                    _ns = int(os.environ.get("SNOWFL_OWEN_VU_FAST_SAMPLES", "1024"))
                    _vu_src = testloader
                    if _vu_src is not None and _ns > 0:
                        _xs, _ys, _got = [], [], 0
                        for _vx, _vy in _vu_src:
                            _xs.append(_vx); _ys.append(_vy); _got += int(_vx.shape[0])
                            if _got >= _ns:
                                break
                        if _xs:
                            _VX = torch.cat(_xs, 0)[:_ns].to(device)
                            if _VX.shape[1] == 1:
                                _VX = _VX.expand(-1, 3, _VX.shape[2], _VX.shape[3])
                            _VY = torch.cat(_ys, 0)[:_ns].to(device)
                            self._vu_val_xy = (_VX, _VY)
                            self._vu_model = model
                            self._vu_geom = (int(exit_i) if exit_i is not None else -1,
                                             float(width_scale_override) if width_scale_override is not None else -1.0,
                                             len(local_keys) if local_keys else -1)
                            print(f"[VU-FAST] STASHED cached full model + fixed val subsample "
                                  f"(n={int(_VX.shape[0])}) -> subsequent coalition scores ~0.2s "
                                  f"(budget: valuation <=10-20s/round)")
                except Exception as _vse:
                    print(f"[VU-FAST] stash failed ({_vse}) -> full eval per call (slow)")

            del model, sd
            try:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass

            return loss, metrics

        return evaluate

    def owen_val_grad_dict(self, local_keys, weights):
        import numpy as _np
        import torch as _torch
        try:
            _vm = getattr(self, "_vu_model", None)
            _vxy = getattr(self, "_vu_val_xy", None)
            if _vm is None or _vxy is None:
                return {}
            _sd = {k: _torch.from_numpy(_np.asarray(w)) for k, w in zip(local_keys, weights)}
            _vm.load_state_dict(_sd, strict=False)
            _vm.train(False)
            for _p in _vm.parameters():
                _p.requires_grad_(True)
                _p.grad = None
            _VX, _VY = _vxy
            _N = int(_VX.shape[0])
            _gb = int(__import__("os").environ.get("SNOWFL_OWEN_VALTARGET_BATCH", "128"))
            _gcap = int(__import__("os").environ.get("SNOWFL_OWEN_VALTARGET_SAMPLES", "512"))
            _Ng = min(_N, max(_gb, _gcap))
            _did = False
            for _b0 in range(0, _Ng, _gb):
                _xb = _VX[_b0:_b0 + _gb]; _yb = _VY[_b0:_b0 + _gb]
                _ob = _vm(_xb)
                if not isinstance(_ob, (list, tuple)):
                    _ob = [_ob]
                _bl = sum(_torch.nn.functional.cross_entropy(_lg, _yb, reduction="mean") for _lg in _ob) / float(len(_ob))
                (_bl * (float(_xb.shape[0]) / float(_Ng))).backward()
                _did = True
                del _ob, _bl
            if not _did:
                return {}
            out = {}
            for _name, _p in _vm.named_parameters():
                if _p.grad is not None:
                    out[_name] = (-_p.grad.detach().reshape(-1).float().cpu().numpy())
            for _p in _vm.parameters():
                _p.grad = None
            return out
        except Exception as _e:
            print(f"[OWEN-VALTARG] val-grad compute failed ({_e}) -> consensus target fallback")
            return {}

    def bind_tolerant_eval(self, server):
        try:
            server.strategy.eval_fn = self.get_eval_fn()
            self._bound_strategy = server.strategy
            try:
                server.strategy._bound_app = self
            except Exception:
                pass
            logger.info("[App] Bound tolerant eval_fn from %s", self.__class__.__name__)
        except Exception as e:
            logger.warning("[App] Could not bind eval_fn: %s", e)

    def run(self, server: Server, reefl=True):
        history = History()
        _num_rounds_done = int(self.ckp.config.app.run.num_rounds)
        if self.start_run > _num_rounds_done:
            _final_present = True
            try:
                if self.save_log_file and os.path.exists(self.save_log_file):
                    import pickle as _pk_dg
                    with open(self.save_log_file, 'rb') as _fh:
                        _res_dg = _pk_dg.load(_fh)
                    _final_present = False
                    for _g in _res_dg.values():
                        for _al in _g.values():
                            for _ps in _al.values():
                                _rl = _ps.get('round') if hasattr(_ps, 'get') else None
                                if _rl and int(_rl[-1]) >= _num_rounds_done:
                                    _final_present = True
            except Exception as _dg_e:
                logger.warning(f"[DONE-GUARD] completeness check failed ({_dg_e}); assuming complete.")
                _final_present = True
            if _final_present:
                logger.info(f"[FULL-RESUME][DONE] start_run={self.start_run} > num_rounds={_num_rounds_done}; "
                            f"run complete (final round present) -- spare chunk exiting immediately.")
                return history
            logger.info(f"[DONE-GUARD-REPAIR] weights complete but final-round metrics MISSING from "
                        f"{self.save_log_file} -- proceeding to one repair eval (no training).")
        data_config = self.ckp.config.data
        data_class = get_func_from_config(data_config)
        dataset = data_class(self.ckp, **data_config.args)

        if not self.server_snip_masks:
            self._warm_snip_masks(force=True)
        self.bind_tolerant_eval(server)

        def _centralized_evaluate(rnd, partition, log=True):
            server_metrics = None
            parameters = server.parameters
            res_cen = server.strategy.evaluate(parameters=parameters, partition=partition)
            if res_cen is not None:
                loss_cen, server_metrics = res_cen
                history.add_loss_centralized(rnd=rnd, loss=loss_cen)
                history.add_metrics_centralized(rnd=rnd, metrics=server_metrics)
                if log:
                    self.ckp.log(server_metrics, step=rnd)
            return server_metrics

        def _valsel_eval_and_log(rnd):
            import random as _r_vs, numpy as _np_vs, torch as _t_vs
            _rng_vs = (_r_vs.getstate(), _np_vs.random.get_state(), _t_vs.get_rng_state(),
                       _t_vs.cuda.get_rng_state_all() if _t_vs.cuda.is_available() else None)
            _vm = None
            try:
                _res_vs = server.strategy.evaluate(parameters=server.parameters, partition='val')
                if _res_vs is not None:
                    _vm = _res_vs[1]
            except Exception as _e_vs:
                logger.warning(f"[VALSEL][rnd {rnd}] validation eval failed: {_e_vs}")
            finally:
                _r_vs.setstate(_rng_vs[0]); _np_vs.random.set_state(_rng_vs[1]); _t_vs.set_rng_state(_rng_vs[2])
                if _rng_vs[3] is not None:
                    _t_vs.cuda.set_rng_state_all(_rng_vs[3])
            if not _vm:
                return None
            _vk = {k: v for k, v in _vm.items() if str(k).startswith('centralized_val_')}
            logger.info(f"[VALSEL][rnd {rnd}] val exit_all={_vk.get('centralized_val_exit_all_acc')} "
                        f"per_exit={[round(float(_vk[k]), 2) for k in sorted(_vk) if k.endswith('_acc') and 'exit_all' not in k]}")
            if self.save_log_file:
                _alpha_vs = 0 if dataset.pre_partition else '_'.join(str(a) for a in dataset.test_alpha.keys())
                for k, v in _vk.items():
                    self.ckp.save_results_logfile(
                        self.mode, _alpha_vs, k, v,
                        ps_type=f"init_{str(self.save_log_file).split('/')[-1]}",
                        filepath=self.save_log_file, reset=False, round_idx=rnd)
            return _vk

        if self.load or self.start_run > 1:
            server.parameters = self.current_weights
            logger.info('[*] Global Parameters Loaded.')
            try:
                _strat = getattr(server, 'strategy', None)
                if _strat is not None and hasattr(_strat, '_maybe_load_checkpoint') \
                        and getattr(_strat, 'load_checkpoint_path', ''):
                    _rr = _strat._maybe_load_checkpoint()
                    logger.info(f'[*] Strategy dynamic state restored (ckpt rnd={_rr}).')
            except Exception as _e:
                logger.warning(f'[CHECKPOINT] strategy state restore failed: {_e}')
        else:
            net_config = self.ckp.config.models.net
            arch_fn = get_func_from_config(net_config)
            initial_net_args = copy.deepcopy(net_config.args)
            initial_net_args.pop("depth", None)
            net = arch_fn(device='cpu', **initial_net_args)

            try:
                init_params = server.strategy.initialize_parameters(None)
            except Exception:
                init_params = None

            if init_params is not None:
                server.parameters = init_params
            else:
                server.parameters = weights_to_parameters(
                    [net.state_dict()[k].cpu().numpy() for k in net.trainable_state_dict_keys]
                )

        logger.info("FL starting")
        app_run_config = self.ckp.config.app.run

        import os as _os
        if _os.environ.get("SNOWFL_FULL_RESUME", "0") == "1":
            try:
                _strat = getattr(server, "strategy", None)
                if _strat is not None and hasattr(_strat, "_save_checkpoint"):
                    _ckdir = _os.path.join(self.ckp.run_dir, "models", "strat_ckpt")
                    _os.makedirs(_ckdir, exist_ok=True)
                    _strat.checkpoint_dir = _ckdir
                    _strat.checkpoint_every = 1
                    _latest = _os.path.join(_ckdir, "latest.pt")
                    if (self.load or self.start_run > 1) and _os.path.exists(_latest):
                        _strat.load_checkpoint_path = _latest
                        _strat._checkpoint_loaded = False
                        _rr = _strat._maybe_load_checkpoint()
                        logger.info(f"[FULL-RESUME] strategy state RESTORED from {_latest} (ckpt rnd={_rr})")
                        try:
                            _rng_path = _os.path.join(_ckdir, "rng_latest.pkl")
                            if _os.path.exists(_rng_path):
                                import random as _rnd_mod, numpy as _np_rng, torch as _t_rng, pickle as _pk_rng
                                with open(_rng_path, "rb") as _fh:
                                    _rng_state = _pk_rng.load(_fh)
                                _rnd_mod.setstate(_rng_state["py"])
                                _np_rng.random.set_state(_rng_state["np"])
                                _ts = _rng_state["torch"]
                                _t_rng.set_rng_state(_ts if isinstance(_ts, _t_rng.Tensor) else _t_rng.tensor(_ts, dtype=_t_rng.uint8))
                                if _rng_state.get("cuda") is not None and _t_rng.cuda.is_available():
                                    try:
                                        _t_rng.cuda.set_rng_state_all(_rng_state["cuda"])
                                    except Exception as _ce:
                                        logger.warning(f"[FULL-RESUME][RNG] cuda rng restore skipped: {_ce}")
                                logger.info(f"[FULL-RESUME][RNG] global RNG state RESTORED "
                                            f"(saved after rnd={_rng_state.get('round')}) -> stream CONTINUES from {_rng_path}")
                            else:
                                logger.warning(f"[FULL-RESUME][RNG] no rng_latest.pkl at {_rng_path} "
                                               f"-> chunk will REPLAY round-1 RNG stream (noise risk on multi-chunk LOCK)")
                        except Exception as _re:
                            logger.warning(f"[FULL-RESUME][RNG] rng-state restore failed: {_re}")
                    else:
                        logger.info(f"[FULL-RESUME] checkpoint_dir set -> {_ckdir} (saving every round)")
            except Exception as _e:
                logger.warning(f"[FULL-RESUME] setup failed: {_e}")

        for rnd in range(self.start_run, app_run_config.num_rounds + 1):
            server_metrics = None
            clients_metrics = None

            res_fit = server.fit_round(rnd=rnd)
            if res_fit:
                parameters_prime, _, (results, _) = res_fit
                clients_metrics = [res[1].metrics for res in results]
                if parameters_prime:
                    server.parameters = parameters_prime

            self.ckp.save(f'results/round_{rnd}.pkl',
                {'round': rnd, 'clients_metrics': clients_metrics, 'server_metrics': None})
            if app_run_config.save_every_n is not None and (rnd == self.start_run or rnd % app_run_config.save_every_n == 0):
                self.ckp.save(f'models/weights_round_{rnd}.pkl', server.parameters)
            if _os.environ.get("SNOWFL_FULL_RESUME", "0") == "1":
                try:
                    _s = getattr(server, "strategy", None)
                    if _s is not None and hasattr(_s, "_save_checkpoint") and getattr(_s, "checkpoint_dir", ""):
                        _s._save_checkpoint(rnd, server.parameters)
                except Exception as _e:
                    logger.warning(f"[FULL-RESUME] strategy checkpoint save failed at rnd={rnd}: {_e}")
                try:
                    _ckdir_rng = getattr(getattr(server, "strategy", None), "checkpoint_dir", "") \
                        or _os.path.join(self.ckp.run_dir, "models", "strat_ckpt")
                    if _ckdir_rng:
                        import random as _rnd_mod, numpy as _np_rng, torch as _t_rng, pickle as _pk_rng
                        _rng_state = {
                            "round": int(rnd),
                            "py":    _rnd_mod.getstate(),
                            "np":    _np_rng.random.get_state(),
                            "torch": _t_rng.get_rng_state(),
                            "cuda":  (_t_rng.cuda.get_rng_state_all() if _t_rng.cuda.is_available() else None),
                        }
                        _os.makedirs(_ckdir_rng, exist_ok=True)
                        _rng_path = _os.path.join(_ckdir_rng, "rng_latest.pkl")
                        _rng_tmp = _rng_path + ".tmp"
                        with open(_rng_tmp, "wb") as _fh:
                            _pk_rng.dump(_rng_state, _fh)
                        _os.replace(_rng_tmp, _rng_path)
                        logger.info(f"[FULL-RESUME][RNG] end-of-round RNG state SAVED (rnd={rnd}) -> {_rng_path}")
                except Exception as _e:
                    logger.warning(f"[FULL-RESUME][RNG] rng-state save failed at rnd={rnd}: {_e}")
            self.ckp.save(f'models/latest_weights.pkl', server.parameters)
            self.ckp.save(f'models/last_round_saved.pkl', rnd)

            if rnd % app_run_config.test_every_n == 0 or rnd == app_run_config.num_rounds:
                logger.debug(f"[Round {rnd}] Evaluating global model on test set.")
                server_metrics = _centralized_evaluate(rnd, 'test')
                logger.info(f"[Round {rnd}] {server_metrics}")
                try:
                    _ea = [round(server_metrics.get(f'centralized_test_exit{e}_acc', float('nan')), 2) for e in range(4)]
                    _all = server_metrics.get('centralized_test_exit_all_acc')
                    _snip = getattr(getattr(server, 'strategy', None), '_snip_any', None)
                    _pm = getattr(getattr(server, 'strategy', None), 'pruning_mode', None)
                    logger.info(f"[TRACE][rnd {rnd}] tag={getattr(self,'save_log_file','?')} exit_all={_all} "
                                f"per_exit(e0..e3)={_ea} snip_active={_snip} pruning_mode={_pm}")
                except Exception as _te:
                    logger.info(f"[TRACE][rnd {rnd}] trace-line failed: {_te}")
                if server_metrics is not None:
                    server_metrics["round"] = rnd
                    for k, v in server_metrics.items():
                        self.ckp.log_summary(k, v)
                        if self.save_log_file:
                            alpha = 0 if dataset.pre_partition else '_'.join(str(a) for a in dataset.test_alpha.keys())
                            self.ckp.save_results_logfile(
                                self.mode, alpha, k, v,
                                ps_type=f"init_{str(self.save_log_file).split('/')[-1]}",
                                filepath=self.save_log_file, reset=False,
                                round_idx=rnd
                            )
                if _os.environ.get("SNOWFL_EVAL_VALID", "0") == "1":
                    _valsel_eval_and_log(rnd)

        try:
            _needs_final = False
            if self.save_log_file and _os.path.exists(self.save_log_file):
                import pickle as _pk_fr
                with open(self.save_log_file, 'rb') as _fh:
                    _res_fr = _pk_fr.load(_fh)
                _needs_final = True
                for _g in _res_fr.values():
                    for _al in _g.values():
                        for _ps in _al.values():
                            _rl = _ps.get('round') if hasattr(_ps, 'get') else None
                            if _rl and int(_rl[-1]) >= int(app_run_config.num_rounds):
                                _needs_final = False
            if _needs_final:
                _fr = int(app_run_config.num_rounds)
                logger.info(f"[DONE-GUARD-REPAIR] appending MISSING final-round metrics (rnd={_fr}, eval-only).")
                _sm = _centralized_evaluate(_fr, 'test')
                if _sm is not None:
                    _sm["round"] = _fr
                    for k, v in _sm.items():
                        self.ckp.log_summary(k, v)
                        if self.save_log_file:
                            alpha = 0 if dataset.pre_partition else '_'.join(str(a) for a in dataset.test_alpha.keys())
                            self.ckp.save_results_logfile(
                                self.mode, alpha, k, v,
                                ps_type=f"init_{str(self.save_log_file).split('/')[-1]}",
                                filepath=self.save_log_file, reset=False, round_idx=_fr)
                if _os.environ.get("SNOWFL_EVAL_VALID", "0") == "1":
                    _valsel_eval_and_log(_fr)
        except Exception as _fr_e:
            logger.warning(f"[DONE-GUARD-REPAIR] final-round repair failed: {_fr_e}")

        if os.environ.get("SNOWFL_SKIP_PERSONALIZED", "1") != "0":
            logger.info("[PERSONALIZED] SKIPPED (default; reported metric is centralized peak "
                        "exit-all, saved per-round above). Set SNOWFL_SKIP_PERSONALIZED=0 to run "
                        "the personalized eval once its CUDA-assert geometry bug is fixed.")
            return
        try:
            _eval_rnd = locals().get("rnd", None)
            if _eval_rnd is None:
                _eval_rnd = int(app_run_config.num_rounds)
            logger.info("Running personalized FL pipeline (final-round personalized eval)")
            _ps = server.evaluate_round(_eval_rnd)
            if _ps is not None:
                _ps_loss, _ps_metrics, _ = _ps
                for _k, _v in (_ps_metrics or {}).items():
                    _key = _k if (_k.startswith("ps_") or _k.startswith("mean_")) else f"ps_{_k}"
                    logger.info(f"[PERSONALIZED] {_key}={_v}")
                    self.ckp.log_summary(_key, _v)
                    if self.save_log_file:
                        _alpha = 0 if dataset.pre_partition else '_'.join(str(a) for a in dataset.test_alpha.keys())
                        self.ckp.save_results_logfile(
                            self.mode, _alpha, _key, _v,
                            ps_type=f'init_{self.ckp.config.name}',
                            filepath=self.save_log_file, reset=False,
                        )
                self.ckp.log_summary("ps_FL_loss", _ps_loss)
                self.ckp.save("results/personalized_final.pkl",
                              {"round": _eval_rnd, "ps_metrics": _ps_metrics, "ps_loss": _ps_loss})
        except Exception as _ps_e:
            logger.warning(f"[PERSONALIZED] evaluate_round failed: {_ps_e}")
            import traceback; traceback.print_exc()

    def _snip_ratio_from_width(self, exit_i: int) -> float:
        try:
            ws = float(self.width_scaling[exit_i])
        except Exception:
            ws = 1.0
        return max(0.0, min(1.0, ws))

    def _ensure_snip_masks_ready(self, force_refresh: bool = True) -> None:
        snip_exits = []
        for exit_i, mode in enumerate(getattr(self, "pruning_mode", [])):
            if str(mode).lower() != "snip":
                continue
            snip_exits.append(exit_i)

            path = f"snip/exit_{exit_i}.pkl"
            need_build = force_refresh
            if not force_refresh:
                existing = self.ckp.load(path)
                need_build = not (isinstance(existing, dict) and len(existing) > 0)

            if need_build:
                m = self._compute_snip_mask(exit_i)
                self._snip_masks[exit_i] = m
                self.ckp.save(path, m)

        if snip_exits:
            import logging
            logging.getLogger(__name__).info(
                f"[SNIP] masks ready for exits {snip_exits} (keep_ratio == width_scaling per-exit)"
            )

    def exit_shape(self, exit_i: int) -> dict:
        mode = "scale"
        try:
            mode = str(self.pruning_mode[exit_i]).lower()
        except Exception:
            pass

        try:
            width = float(self.width_scaling[exit_i])
        except Exception:
            width = 1.0

        if mode == "snip":
            if exit_i not in self._snip_masks or not self._snip_masks[exit_i]:
                self._snip_masks[exit_i] = self._compute_snip_mask(exit_i, keep_ratio=width)
            return {"snip_mask": self._snip_masks[exit_i]}

        return {"width_scale": width}

    def _compute_snip_mask(self, exit_i: int, keep_ratio: Optional[float] = None) -> dict:
        from copy import deepcopy
        from src.models.snip_utils import (
            compute_snip_channel_scores,
            build_scale_targets_for_resnet,
            masks_from_snip_and_targets,
        )

        if keep_ratio is None:
            keep_ratio = self._snip_ratio_from_width(exit_i)
        keep_ratio = float(max(0.0, min(1.0, keep_ratio)))

        net_cfg  = self.ckp.config.models.net
        arch_fn  = get_func_from_config(net_cfg)

        from src.models.gru_prune_utils import compute_snip_unit_scores_gru

        probe = arch_fn(device="cpu", **deepcopy(net_cfg.args))
        is_gru = hasattr(probe, "gru")

        if is_gru:
            net_args = deepcopy(net_cfg.args)
            net_args["num_layers"]     = exit_i + 1
            net_args["no_of_exits"]    = exit_i + 1
            net_args["last_exit_only"] = True
            model = arch_fn(device="cpu", **net_args)

            data_cfg = self.ckp.config.data
            data_cls = get_func_from_config(data_cfg)
            dataset  = data_cls(self.ckp, **data_cfg.args)
            bs = int(getattr(self.ckp.config.app.eval_fn, "batch_size", 64))
            loader = dataset.get_dataloader(
                data_pool="train", partition="val",
                batch_size=bs, augment=False, num_workers=0, shuffle=False
            )

            pad_idx = int(getattr(model, "pad_idx", 0))
            ce = torch.nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="mean")
            scores = compute_snip_unit_scores_gru(
                model, loader, ce, exit_id=(exit_i if exit_i >= 0 else -1),
                device="cpu", num_batches=1, max_per_batch=bs, log_prefix=f"[SNIP-GRU:e{exit_i}] "
            )

            keep_ratio = self._snip_ratio_from_width(exit_i) if keep_ratio is None else float(keep_ratio)
            H = int(scores.numel())
            k = max(1, min(H, int(round(keep_ratio * H))))
            keep_idx = torch.topk(scores, k=k, largest=True).indices.cpu().tolist()

            return {"units": keep_idx}
        probe = arch_fn(device="cpu", **deepcopy(net_cfg.args))
        if exit_i >= len(getattr(probe, "blks_to_exit", [])):
            raise ValueError(f"[SNIP] exit {exit_i} out of range for this architecture")
        blk_to_exit = int(probe.blks_to_exit[exit_i])
        blks_prefix = list(probe.blks_to_exit[: exit_i + 1])
        del probe

        net_args = deepcopy(net_cfg.args)
        net_args["depth"]          = blk_to_exit + 1
        net_args["blks_to_exit"]   = blks_prefix
        net_args["no_of_exits"]    = exit_i + 1
        net_args["width_scale"]    = 1.0
        net_args["last_exit_only"] = True

        device = torch.device("cpu")
        model  = arch_fn(device=device, **net_args)
        model.zero_grad(set_to_none=True)

        data_cfg = self.ckp.config.data
        data_cls = get_func_from_config(data_cfg)
        dataset  = data_cls(self.ckp, **data_cfg.args)

        bs = int(getattr(self.ckp.config.app.eval_fn, "batch_size", 64))
        loader = None
        src    = None

        try:
            loader = dataset.get_dataloader(
                data_pool="train", partition="val",
                batch_size=bs, augment=False, num_workers=0, shuffle=False
            )
            src = "train/train"
        except Exception:
            raise
            C, H, W = 3, 32, 32
            num_classes = int(net_args.get("num_classes", 10))
            g = torch.Generator().manual_seed(12345)
            x = torch.randn(bs, C, H, W, generator=g)
            y = torch.randint(0, num_classes, (bs,), generator=g)
            loader = [(x, y)]
            src = "dummy"

        scores = compute_snip_channel_scores(
            model, loader, nn.CrossEntropyLoss(), device=device,
            num_batches=1, max_per_batch=bs, log_prefix=f"[SNIP:e{exit_i}] "
        )

        if keep_ratio >= 1.0:
            return {}

        targets = build_scale_targets_for_resnet(model, keep_ratio)
        masks   = masks_from_snip_and_targets(scores, targets, model)

        masks = {k: (v if isinstance(v, list) else list(v)) for k, v in masks.items()}

        kept = {k: len(v) for k, v in masks.items()}
        print(f"[SNIP/exit{exit_i}] src={src} keep_ratio={keep_ratio:.3f} layers_pruned={len(kept)} "
            f"sample={list(kept.items())[:4]} ...")

        return masks

    def _warm_snip_masks(self, force: bool = True) -> None:
        exits = []
        for i, mode in enumerate(getattr(self, "pruning_mode", []) or []):
            if str(mode).lower() != "snip":
                continue
            if force or i not in self._snip_masks or not self._snip_masks[i]:
                width = float(self.width_scaling[i]) if self.width_scaling else 1.0
                self._snip_masks[i] = self._compute_snip_mask(i, keep_ratio=width)
            exits.append(i)
        if exits:
            logger.info(f"[APP]Warmed SNIP masks for exits: {exits}")
