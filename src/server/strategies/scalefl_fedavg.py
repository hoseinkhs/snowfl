from src.server.strategies import EarlyExitFedAvgSC


import torch
import numpy as np
import copy
import logging
import hashlib
from src.server.strategies.chunk_resume import snapshot as _resume_snapshot, save_strategy_checkpoint, load_strategy_checkpoint
import math
import re as _re
from typing import Dict, Optional, Tuple, List
from flwr.server.client_proxy import ClientProxy
from src.utils import get_func_from_config
from flwr.common import (
    EvaluateRes, Parameters, Scalar, FitRes,
    parameters_to_weights, weights_to_parameters,
)

import torch.nn as nn
from src.models.snip_utils import (
    compute_snip_channel_scores,
    compute_taylor_bn_channel_scores,
    compute_grasp_channel_scores,
    compute_bn_gamma_channel_scores,
    compute_magnitude_channel_scores,
    create_resnet_channel_masks,
)
from src.models.synflow_utils import compute_synflow_channel_scores

from src.models.model_utils import prune
from collections import defaultdict

logger = logging.getLogger(__name__)
NDArray = np.ndarray
NDArrays = List[NDArray]

import ast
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
                inner = s[1:-1] if s.endswith("]") else s[1:]
                return [tok.strip().strip("'\"").lower() for tok in inner.split(",") if tok.strip()]
        return [s.lower()]
    return []


def _is_gru_2d_weight(name: str) -> bool:
    return name.startswith("gru_layers.") and (name.endswith(".weight_ih_l0") or name.endswith(".weight_hh_l0"))

def _is_gru_bias(name: str) -> bool:
    return name.startswith("gru_layers.") and (name.endswith(".bias_ih_l0") or name.endswith(".bias_hh_l0"))

def _gru_layer_idx(name: str) -> int:
    try:
        return int(name.split(".")[1])
    except Exception:
        return -1

def _keywise_mask(name: str, shape, scale: float):
    if _is_gru_2d_weight(name):
        O, I = shape
        if O % 3 != 0:
            pass
        else:
            H = O // 3
            K = max(1, int(round(H * scale)))
            li = _gru_layer_idx(name)
            is_ih = name.endswith(".weight_ih_l0")
            if is_ih and li == 0:
                i_keep = I
            else:
                i_keep = max(1, int(round(I * scale)))
            m = torch.zeros((O, I), dtype=torch.bool)
            for g in range(3):
                m[g * H : g * H + K, :i_keep] = True
            return m

    if _is_gru_bias(name):
        C, = shape
        if C % 3 == 0:
            H = C // 3
            K = max(1, int(round(H * scale)))
            m = torch.zeros((C,), dtype=torch.bool)
            for g in range(3):
                m[g * H : g * H + K] = True
            return m

    if name == "embedding.weight":
        return torch.ones(shape, dtype=torch.bool)

    import os as _os_kw
    if _os_kw.environ.get("SNOWFL_GRU_HEAD_NOMASK", "") == "1" \
       and name.startswith("exit_heads.") and name.endswith(".fc.weight") \
       and len(shape) == 2 and shape[0] <= 100 and shape[1] >= 128:
        return torch.ones(shape, dtype=torch.bool)
    if name.endswith(".fc.weight") or name.endswith("linear.weight"):
        O, I = shape
        i = max(1, math.floor(I * scale))
        m = torch.zeros((O, I), dtype=torch.bool)
        m[:, :i] = True
        return m
    if name.endswith(".fc.bias") or name.endswith("linear.bias"):
        return torch.ones(shape, dtype=torch.bool)

    if len(shape) == 4 and name == "conv1.weight":
        OC, IC, KH, KW = shape
        oc = max(1, math.floor(OC * scale))
        m = torch.zeros((OC, IC, KH, KW), dtype=torch.bool)
        m[:oc, :, :, :] = True
        return m

    if len(shape) == 4:
        OC, IC, KH, KW = shape
        oc = max(1, math.floor(OC * scale))
        ic = max(1, math.floor(IC * scale))
        m = torch.zeros((OC, IC, KH, KW), dtype=torch.bool)
        m[:oc, :ic, :, :] = True
        return m

    if len(shape) == 1:
        C = shape[0]
        c = max(1, math.floor(C * scale))
        m = torch.zeros((C,), dtype=torch.bool)
        m[:c] = True
        return m

    if len(shape) == 2:
        O, I = shape
        o = max(1, math.floor(O * scale))
        i = max(1, math.floor(I * scale))
        m = torch.zeros((O, I), dtype=torch.bool)
        m[:o, :i] = True
        return m

    return torch.ones(shape, dtype=torch.bool)


def _sig_for_keys(keys: List[str]) -> str:
    return hashlib.sha1("|".join(keys).encode("utf-8")).hexdigest()[:10]

def _shape(t):
    if isinstance(t, np.ndarray): return tuple(t.shape)
    if isinstance(t, torch.Tensor): return tuple(t.shape)
    return None

def validate_pruned(update_keys, ref_sd, pruned_map, logger):
    bad = []
    miss = []
    for k in update_keys:
        if k not in pruned_map:
            miss.append(k);
            continue
        if _shape(pruned_map[k]) != _shape(ref_sd[k]):
            bad.append(f"{k}: pruned{_shape(pruned_map[k])} != ref{_shape(ref_sd[k])}")
    if miss or bad:
        logger.error("[SNIP] Index-aware prune mismatch.\n"
                     + (f"Missing keys: {miss[:6]}..." if miss else "")
                     + ("\nMismatched: " + "\n".join(bad[:12]) if bad else ""))
        return False
    return True

def _build_global_val_loader(ckp):
    from collections import Counter
    from src.utils import get_func_from_config

    data_cfg = ckp.config.data
    data_cls = get_func_from_config(data_cfg)
    dataset  = data_cls(ckp, **data_cfg.args)
    bs = int(getattr(ckp.config.app.eval_fn, "batch_size", 64))

    try:
        dl = dataset.get_dataloader(
            data_pool="server",
            partition="val",
            batch_size=bs,
            augment=False,
            num_workers=0,
        )
    except Exception as e:
        raise RuntimeError(f"[SERVER] No central validation split available (server/val): {e}")

    try:
        ds = getattr(dl, "dataset", None)
        ds_name = type(ds).__name__ if ds is not None else "UnknownDataset"
        n_ds = len(ds) if ds is not None else "?"
        n_batches = len(dl) if hasattr(dl, "__len__") else "?"
        print(f"[SERVER] Using VALIDATION split (server/val): dataset={ds_name} size={n_ds} batches={n_batches}")
        xb, yb = next(iter(dl))
        hist = Counter(yb.detach().cpu().numpy().ravel().tolist())
        top = ", ".join([f"{k}:{v}" for k, v in sorted(hist.items())[:10]])
        print(f"[SERVER] VAL first_batch: shape={tuple(xb.shape)} labels({len(hist)} uniq)={{ {top} }}")
    except Exception as e:
        print(f"[SERVER] Validation loader inspection failed: {e}")

    return dl

class ScaleFLFedAvg(EarlyExitFedAvgSC):
    def __init__(self, *args, **kwargs):
        for _k in (
            'owen_enabled',
            'runtime_owen_schedule', 'owen_agg_warmup',
            'bn_bootstrap', 'bn_sync_every', 'bn_on_regroup',
            'bn_calib_source', 'bn_calib_batches',
            'per_exit_floor_scale', 'owen_clip_floor', 'owen_clip_ceil',
            'owen_value_amplify',
        ):
            kwargs.pop(_k, None)
        super().__init__(*args, **kwargs)
        assert self.aggregation == "fedavg"
        self.clients_exit: Dict[str, int] = {}
        self._mask_cache = {}
        self._snip_mask_cache = {}

        self._inclusive_mode = str(
            getattr(self.ckp.config.app.args, "training_loss", "exclusive")
        ).lower() == "inclusive"

        raw_modes = _parse_modes(getattr(self.ckp.config.app.args, "pruning_mode", []))
        self._has_synflow = any(m == "synflow" for m in raw_modes)
        self.pruning_mode = [("snip" if m == "synflow" else m) for m in raw_modes]
        _malformed = [m for m in self.pruning_mode if ("[" in m or "]" in m or "," in m)]
        if _malformed:
            raise ValueError(
                f"[FATAL][pruning_mode] unparsed/invalid mode(s) {_malformed} in {self.pruning_mode!r} "
                f"(raw {raw_modes!r}). An UNQUOTED CLI list such as app.args.pruning_mode=[snip,snip,none,none] "
                f"parses to a single string and DISABLES SNIP. Quote the elements: "
                f"app.args.pruning_mode=\"['snip','snip','none','none']\"."
            )
        self._snip_any = any(m == "snip" for m in self.pruning_mode)

        if self._snip_any:
            scorer = "SynFlow (data-free)" if self._has_synflow else "SNIP"
            print(f"[SCALEFL]Structured pruning enabled ({scorer}): pruning_mode={raw_modes}")

        self._central_snip_enabled: bool = True
        self._central_snip_batches: int = int(getattr(self.ckp.config.app.args, "snip_batches", 540))
        self._snip_refresh_every: int = int(getattr(self.ckp.config.app.args, "snip_refresh_every", 10))
        self._server_val_loader = None
        self._snip_masks_by_exit: Dict[int, Dict[str, List[int]]] = {}
        self._snip_roll_round: int = 0

        self._all_full_keys = list(self.all_sd_keys)
        self._full_template_params = weights_to_parameters(self._initial_full_weights)
        self._last_global_params = self._full_template_params
        self._prefix_param_idxs: Dict[int, Dict[str, List[torch.Tensor]]] = {}

        self.trainable_sd_keys = list(self.global_sd_keys)
        self.width_scaling = self.ckp.config.app.args.width_scaling

        assert len(self.width_scaling) == self.no_of_exits

        arch_fn = get_func_from_config(self.net_config)

        self.exit_local_sd_keys: Dict[int, List[str]] = {}
        self.exit_full_sd_keys: Dict[int, List[str]] = {}
        self.param_idxs: Dict[int, Dict[str, List[torch.Tensor]]] = {}
        self._narrow_shapes_by_exit: Dict[int, Dict[str, Tuple[int, ...]]] = {}

        self._exit_index_map: Dict[int, Dict[str, Dict[str, List[int]]]] = {}
        self._round_index_map: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
        self._index_map_mask_id: Dict[int, int] = {}

        for exit_i, width_scale in enumerate(self.width_scaling):
            net_args = copy.deepcopy(self.net_config.args)
            blk_to_exit = self.blks_to_exit[exit_i]
            net_args["depth"]        = blk_to_exit + 1
            net_args["blks_to_exit"] = self.blks_to_exit[: exit_i + 1]
            net_args["no_of_exits"]  = exit_i + 1
            net_args["width_scale"]  = width_scale

            local_net = arch_fn(device="cpu", **net_args)
            sd_local = local_net.state_dict()

            model_trainables = [k for k in local_net.trainable_state_dict_keys if k in self.global_sd_keys]

            if self._inclusive_mode:
                prefixes = [f"exit_heads.{j}." for j in range(exit_i + 1)]
                def _ok(k: str) -> bool:
                    if not k.startswith("exit_heads."):
                        return True
                    return any(k.startswith(p) for p in prefixes)
            else:
                head_prefix = f"exit_heads.{exit_i}."
                import os as _os_cn
                _colloc_on = _os_cn.environ.get("SNOWFL_COLLOC_EXIT_NORM", "1") not in ("0", "off", "false")
                _collocated = _colloc_on and (len(set(self.blks_to_exit)) == 1)
                norm_prefix = f"exit_norms.{exit_i}."
                def _ok(k: str, _hp=head_prefix, _np=norm_prefix, _co=_collocated) -> bool:
                    if k.startswith("exit_heads."):
                        return k.startswith(_hp)
                    if _co and k.startswith("exit_norms."):
                        return k.startswith(_np)
                    return True
                if _collocated and exit_i == 0:
                    print(f"[COLLOC-NORM] server: collocated exits {list(self.blks_to_exit)} -> "
                          f"exit_norms.{{g}} masked per-tier (one head+norm per tier)")

            _tm_pref = f"tier_mod.{exit_i}."
            def _tm_ok(k: str, _p=_tm_pref) -> bool:
                return (not k.startswith("tier_mod.")) or k.startswith(_p)

            local_keys = [k for k in model_trainables if _ok(k) and _tm_ok(k)]
            self.exit_local_sd_keys[exit_i] = local_keys

            sd_full_keys = [k for k in sd_local.keys()
                            if (_ok(k) and _tm_ok(k)) or ('.running_' in k) or ('num_batches_tracked' in k)]
            self.exit_full_sd_keys[exit_i] = [k for k in sd_full_keys if k in self._all_full_keys]

            self._narrow_shapes_by_exit[exit_i] = {
                k: tuple(v.shape) for k, v in sd_local.items()
            }

            idx = {}
            for k, v in sd_local.items():
                if k in model_trainables:
                    idx[k] = [torch.arange(s) for s in v.shape]
            self.param_idxs[exit_i] = idx
            prefix_idx: Dict[str, List[torch.Tensor]] = {}
            for k, v in sd_local.items():
                if k not in model_trainables:
                    continue
                base = [torch.arange(s) for s in v.shape]
                if (_is_gru_2d_weight(k) or _is_gru_bias(k)) and float(width_scale) < 0.999:
                    Hp = int(v.shape[0]) // 3
                    import os as _os_gh
                    _gshape = getattr(self, 'global_sd_shapes', {}).get(k)
                    if _gshape is not None and _os_gh.environ.get('SNOWFL_GRU_LEGACY_H', '0') != '1':
                        H_full = int(_gshape[0]) // 3
                    else:
                        H_full = int(round(Hp / float(width_scale))) if float(width_scale) > 0 else Hp
                    from src.models.gru_prune_utils import _gate_rows_for_units
                    base[0] = _gate_rows_for_units(int(H_full), torch.arange(Hp))
                prefix_idx[k] = base
            self._prefix_param_idxs[exit_i] = prefix_idx
            logger.info(f"[ScaleFL] exit {exit_i}: width={width_scale} trainables={len(local_keys)}")

        self._global_index_of: Dict[str, int] = {k: i for i, k in enumerate(self.global_sd_keys)}

        self._exit_to_indices: Dict[int, List[int]] = {}
        for exit_i, keys in self.exit_local_sd_keys.items():
            idxs = [self._global_index_of[k] for k in keys if k in self._global_index_of]
            self._exit_to_indices[exit_i] = idxs

        self._global_trainables_len: int = len(self.global_sd_keys)
        full_params = self._ensure_full_global()
        full_list = parameters_to_weights(full_params)
        full_shapes = {k: np.asarray(w).shape for k, w in zip(self._all_full_keys, full_list)}
        self._full_shapes = full_shapes

        self._level_idx = []
        for s in self.width_scaling:
            masks = {k: _keywise_mask(k, full_shapes[k], s) for k in self._all_full_keys}
            self._level_idx.append(masks)

        self._sig2keys: Dict[str, Tuple[int, str, List[str]]] = {}
        for lid, keys in self.exit_local_sd_keys.items():
            self._sig2keys[_sig_for_keys(keys)] = (lid, "train", keys)
        for lid, keys in self.exit_full_sd_keys.items():
            self._sig2keys[_sig_for_keys(keys)] = (lid, "full", keys)
        self._sig2keys[_sig_for_keys(self.global_sd_keys)] = (-1, "global_train", self.global_sd_keys)
        self._sig2keys[_sig_for_keys(self._all_full_keys)] = (-1, "full_all", self._all_full_keys)

    def _ensure_server_val(self):
        if self._server_val_loader is None:
            print("[SERVER] Building global validation loader for SNIP...")
            self._server_val_loader = _build_global_val_loader(self.ckp)


    def get_trainable_indices_for_exit(self, exit_i: int) -> Optional[List[int]]:
        try:
            return list(self._exit_to_indices[int(exit_i)])
        except Exception:
            return None

    def get_trainable_indices_for_client(self, cid: str) -> Optional[List[int]]:
        try:
            if hasattr(self, "clients_exit") and isinstance(self.clients_exit, dict) and cid in self.clients_exit:
                exit_i = int(self.clients_exit[cid])
            else:
                exit_i = int(cid) % max(1, self.no_of_exits)
            return self.get_trainable_indices_for_exit(exit_i)
        except Exception:
            return None

    def get_global_trainables_len(self) -> Optional[int]:
        try:
            return int(self._global_trainables_len)
        except Exception:
            return None

    def get_clients_exit_map(self) -> Dict[str, int]:
        try:
            return dict(getattr(self, "clients_exit", {}))
        except Exception:
            return {}

    def _compute_global_snip_scores(self) -> Dict[str, torch.Tensor]:
        if hasattr(self, '_global_snip_scores') and self._global_snip_scores is not None:
            return self._global_snip_scores

        scoring_method = "synflow" if getattr(self, "_has_synflow", False) else "snip"

        device = torch.device("cpu")

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)

        deepest_exit = len(self.blks_to_exit) - 1
        blk_to = self.blks_to_exit[deepest_exit]
        net_args["depth"] = blk_to + 1
        net_args["blks_to_exit"] = list(self.blks_to_exit)
        net_args["no_of_exits"] = len(self.blks_to_exit)
        net_args["width_scale"] = 1.0

        model = arch_fn(device="cpu", **net_args).train()

        try:
            _full_arrs = parameters_to_weights(self._ensure_full_global())
            if len(_full_arrs) == len(self._all_full_keys):
                _trained_sd = {
                    k: torch.as_tensor(np.asarray(w))
                    for k, w in zip(self._all_full_keys, _full_arrs)
                }
                _msd = model.state_dict()
                _loaded = 0
                for _k in list(_msd.keys()):
                    _tv = _trained_sd.get(_k)
                    if _tv is not None and tuple(_tv.shape) == tuple(_msd[_k].shape):
                        _msd[_k] = _tv.to(_msd[_k].dtype)
                        _loaded += 1
                model.load_state_dict(_msd, strict=False)
                model.train()
                print(f"[SERVER][SNIP][GLOBAL] Loaded TRAINED global into scoring "
                      f"model: {_loaded}/{len(_msd)} tensors matched")
            else:
                logger.warning(
                    "[SERVER][SNIP][GLOBAL] global len=%d != full keys=%d -> "
                    "scoring INIT weights (fallback)",
                    len(_full_arrs), len(self._all_full_keys),
                )
        except Exception as _e:
            logger.warning(f"[SERVER][SNIP][GLOBAL] trained-weight load failed "
                           f"({_e}); scoring INIT weights (fallback)")

        if scoring_method == "synflow":
            tag = "[SERVER][SynFlow][GLOBAL] "
            print(f"{tag}Computing DATA-FREE scores from full model (depth={blk_to+1}, exits={len(self.blks_to_exit)})")

            scores = compute_synflow_channel_scores(
                model=model,
                device=str(device),
                num_iters=1,
                log_prefix=tag,
            )
        else:
            self._ensure_server_val()
            valloader = self._server_val_loader

            try:
                n_batches = len(valloader)
            except TypeError:
                n_batches = None
            used = self._central_snip_batches if n_batches is None else min(self._central_snip_batches, n_batches)

            import os as _os_ver
            _saliency = _os_ver.environ.get("SNOWFL_SNIP_SALIENCY", "snip").strip().lower()
            _budget_mode = "global" if _os_ver.environ.get("SNOWFL_SNIP_BUDGET", "").strip().lower() == "global" \
                else ("perstage" if _os_ver.environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "") not in ("", "0") else "uniform")
            print(f"[SERVER][SNIP][GLOBAL] [SNIP-VER] saliency={_saliency} budget={_budget_mode} "
                  f"(arm: SNOWFL_SNIP_SALIENCY={_saliency}, SNOWFL_SNIP_BUDGET={_budget_mode})")
            scores, tag = self._dispatch_saliency(
                model=model, valloader=valloader, used=used, n_batches=n_batches,
                exit_index=None, tag_scope="GLOBAL", depth=blk_to + 1,
                n_exits=len(self.blks_to_exit), saliency=_saliency,
            )

        print(f"{tag}Computed scores for {len(scores)} layers")

        for layer_name in ["conv1", "layers.0.0.conv1", "layers.1.0.conv1", "layers.2.0.conv1"]:
            if layer_name in scores:
                sc = scores[layer_name]
                n_ch = sc.numel()
                top5_idx = torch.topk(sc, min(5, n_ch), largest=True).indices.tolist()
                bot5_idx = torch.topk(sc, min(5, n_ch), largest=False).indices.tolist()
                top5_scores = [f"{sc[i].item():.4f}" for i in top5_idx]
                print(f"{tag}{layer_name}: {n_ch} ch, TOP-5 idx={top5_idx} scores={top5_scores}, BOT-5 idx={bot5_idx}")

        self._global_snip_scores = scores
        return scores

    def _dispatch_saliency(self, model, valloader, used, n_batches, exit_index,
                           tag_scope, depth, n_exits, saliency):
        _ce = nn.CrossEntropyLoss()
        _nb = max(1, used)
        _scope = f"[exit {exit_index}]" if exit_index is not None else "[GLOBAL]"
        if saliency == "taylor_bn":
            tag = f"[SERVER][TAYLOR-BN][{tag_scope}] "
            print(f"{tag}saliency=taylor_bn: Taylor-FO-BN scores {_scope} "
                  f"(depth={depth}, exits={n_exits}) batches={_nb}")
            scores = compute_taylor_bn_channel_scores(
                model=model, onebatch_or_loader=valloader, loss_fn=_ce,
                device="cpu", num_batches=_nb, max_per_batch=540,
                exit_index=exit_index, log_prefix=tag,
            )
        elif saliency == "grasp":
            tag = f"[SERVER][GRASP][{tag_scope}] "
            print(f"{tag}saliency=grasp: GraSP 2nd-order scores {_scope} "
                  f"(depth={depth}, exits={n_exits}) batches={_nb}")
            scores = compute_grasp_channel_scores(
                model=model, onebatch_or_loader=valloader, loss_fn=_ce,
                device="cpu", num_batches=_nb, max_per_batch=540,
                exit_index=exit_index, log_prefix=tag,
            )
        elif saliency == "bn_gamma":
            tag = f"[SERVER][BN-GAMMA][{tag_scope}] "
            print(f"{tag}saliency=bn_gamma: Network-Slimming |BN.gamma| {_scope} "
                  f"(depth={depth}, exits={n_exits}) DATA-FREE")
            scores = compute_bn_gamma_channel_scores(model=model, log_prefix=tag)
        elif saliency == "magnitude":
            tag = f"[SERVER][MAGNITUDE][{tag_scope}] "
            print(f"{tag}saliency=magnitude: |W|.sum {_scope} "
                  f"(depth={depth}, exits={n_exits}) DATA-FREE")
            scores = compute_magnitude_channel_scores(model=model, log_prefix=tag)
        else:
            tag = f"[SERVER][SNIP][{tag_scope}] "
            print(f"{tag}Computing scores {_scope} (depth={depth}, exits={n_exits}) "
                  f"batches={_nb}/{n_batches if n_batches is not None else '?'}")
            scores = compute_snip_channel_scores(
                model=model, onebatch_or_loader=valloader, loss_fn=_ce,
                device="cpu", num_batches=_nb, max_per_batch=540,
                exit_index=exit_index, log_prefix=tag,
            )
        return scores, tag

    def _compute_perexit_snip_scores(self):
        if getattr(self, "_perexit_snip_scores", None) is not None:
            return self._perexit_snip_scores

        import os as _os_pe
        _saliency = _os_pe.environ.get("SNOWFL_SNIP_SALIENCY", "snip").strip().lower()
        if not getattr(self, "_has_synflow", False):
            self._ensure_server_val()
        valloader = self._server_val_loader
        try:
            n_batches = len(valloader) if valloader is not None else None
        except TypeError:
            n_batches = None
        used = self._central_snip_batches if n_batches is None \
            else min(self._central_snip_batches, n_batches)

        arch_fn = get_func_from_config(self.net_config)
        scores_by_exit: Dict[int, Dict[str, torch.Tensor]] = {}
        for exit_i in range(len(self.width_scaling)):
            net_args = copy.deepcopy(self.net_config.args)
            blk_to = self.blks_to_exit[exit_i]
            net_args["depth"] = blk_to + 1
            net_args["blks_to_exit"] = self.blks_to_exit[:exit_i + 1]
            net_args["no_of_exits"] = exit_i + 1
            net_args["width_scale"] = 1.0
            model = arch_fn(device="cpu", **net_args).train()
            try:
                _full_arrs = parameters_to_weights(self._ensure_full_global())
                if len(_full_arrs) == len(self._all_full_keys):
                    _trained = {k: torch.as_tensor(np.asarray(w))
                                for k, w in zip(self._all_full_keys, _full_arrs)}
                    _msd = model.state_dict(); _loaded = 0
                    for _k in list(_msd.keys()):
                        _tv = _trained.get(_k)
                        if _tv is not None and tuple(_tv.shape) == tuple(_msd[_k].shape):
                            _msd[_k] = _tv.to(_msd[_k].dtype); _loaded += 1
                    model.load_state_dict(_msd, strict=False); model.train()
            except Exception as _pe_e:
                logger.warning(f"[SERVER][SNIP][PEREXIT] exit {exit_i} trained-weight "
                               f"load failed ({_pe_e}); scoring INIT weights")
            scores, _ = self._dispatch_saliency(
                model=model, valloader=valloader, used=used, n_batches=n_batches,
                exit_index=exit_i, tag_scope=f"PEREXIT", depth=blk_to + 1,
                n_exits=exit_i + 1, saliency=_saliency,
            )
            scores_by_exit[exit_i] = scores
            print(f"[SERVER][SNIP][PEREXIT] exit {exit_i}: scored {len(scores)} convs "
                  f"on its OWN sub-network (depth={blk_to + 1})")
        self._perexit_snip_scores = scores_by_exit
        return scores_by_exit

    _STRUCTURED_PRUNING_MODES = {"snip", "synflow"}

    def _arch_is_recurrent(self) -> bool:
        cached = getattr(self, "_recurrent_arch_cache", None)
        if cached is not None:
            return cached
        is_rec = False
        try:
            arch_fn = get_func_from_config(self.net_config)
            net_args = copy.deepcopy(self.net_config.args)
            net_args["no_of_exits"] = len(self.blks_to_exit)
            net_args["blks_to_exit"] = list(self.blks_to_exit)
            probe = arch_fn(device="cpu", **net_args)
            is_rec = hasattr(probe, "gru_layers") and not hasattr(probe, "conv1")
            del probe
        except Exception as e:
            logger.warning(f"[ARCH-PROBE] recurrent detection failed ({e}); assuming conv")
            is_rec = False
        self._recurrent_arch_cache = is_rec
        return is_rec

    def _arch_is_vit(self) -> bool:
        cached = getattr(self, "_vit_arch_cache", None)
        if cached is not None:
            return cached
        is_vit = False
        try:
            from src.models.vit_prune_utils import model_is_vit_blocks
            arch_fn = get_func_from_config(self.net_config)
            net_args = copy.deepcopy(self.net_config.args)
            net_args["no_of_exits"] = len(self.blks_to_exit)
            net_args["blks_to_exit"] = list(self.blks_to_exit)
            probe = arch_fn(device="cpu", **net_args)
            is_vit = model_is_vit_blocks(probe)
            del probe
        except Exception as e:
            logger.warning(f"[ARCH-PROBE] vit detection failed ({e}); assuming conv")
            is_vit = False
        self._vit_arch_cache = is_vit
        return is_vit

    def _compute_central_masks_for_exits_gru(self) -> Dict[int, Dict[str, List[int]]]:
        from src.models.gru_prune_utils import (
            compute_snip_unit_scores_gru_layers, build_nested_gru_unit_masks,
        )

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        net_args["no_of_exits"] = len(self.blks_to_exit)
        net_args["blks_to_exit"] = list(self.blks_to_exit)
        model = arch_fn(device="cpu", **net_args)
        n_layers = len(model.gru_layers)

        self._ensure_server_val()
        valloader = self._server_val_loader
        try:
            n_batches = len(valloader)
        except TypeError:
            n_batches = None
        used = self._central_snip_batches if n_batches is None else min(self._central_snip_batches, n_batches)
        tag = "[SERVER][SNIP-GRU][GLOBAL] "
        print(f"{tag}per-layer hidden-unit saliency | layers={n_layers} batches_used={used}/{n_batches}")
        if __import__('os').environ.get("SNOWFL_SNIP_RESCORE_FROM_GLOBAL", "0") == "1":
            try:
                _full_arrs = parameters_to_weights(self._ensure_full_global())
                if len(_full_arrs) == len(self._all_full_keys):
                    _trained_sd = {k: torch.as_tensor(np.asarray(w))
                                   for k, w in zip(self._all_full_keys, _full_arrs)}
                    _msd = model.state_dict()
                    _loaded = 0
                    for _k in list(_msd.keys()):
                        _tv = _trained_sd.get(_k)
                        if _tv is not None and tuple(_tv.shape) == tuple(_msd[_k].shape):
                            _msd[_k] = _tv.to(_msd[_k].dtype); _loaded += 1
                    model.load_state_dict(_msd, strict=False); model.train()
                    print(f"{tag}RESCORE_FROM_GLOBAL loaded {_loaded}/{len(_msd)} tensors")
            except Exception as _e:
                print(f"{tag}RESCORE_FROM_GLOBAL failed ({type(_e).__name__}) - scoring init model")
        import os as _os
        _warm = 0
        try:
            _warm = int(_os.environ.get("SNOWFL_SNIP_GRU_WARMUP_STEPS", "0"))
        except Exception:
            _warm = 0
        if _warm > 0:
            try:
                _opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
                _lossf = nn.CrossEntropyLoss()
                model.train()
                _done = 0
                while _done < _warm:
                    for _xb, _yb in valloader:
                        _xb = _xb.long(); _yb = _yb.long()
                        _opt.zero_grad()
                        _out = model(_xb)
                        _lg = _out[-1] if isinstance(_out, (list, tuple)) else _out
                        _lu = _lg[:, :-1, :].contiguous(); _tg = _yb[:, 1:].contiguous()
                        _B, _T, _V = _lu.shape
                        _loss = _lossf(_lu.reshape(_B * _T, _V), _tg.reshape(_B * _T))
                        _loss.backward(); _opt.step()
                        _done += 1
                        if _done >= _warm:
                            break
                model.eval(); model.zero_grad(set_to_none=True)
                print(f"{tag}[WARMUP] trained saliency model {_done} steps "
                      f"(last next-token CE={float(_loss):.4f}) before SNIP scoring")
            except Exception as _we:
                print(f"{tag}[WARMUP] failed ({_we}); falling back to init-time saliency")
                model.zero_grad(set_to_none=True)
        scores = compute_snip_unit_scores_gru_layers(
            model, valloader, nn.CrossEntropyLoss(), exit_id=-1,
            device="cpu", num_batches=max(8, int(used)), log_prefix=tag,
        )

        snip_exits = []
        masks_by_exit: Dict[int, Dict[str, List[int]]] = {}
        for exit_i, keep in enumerate(self.width_scaling):
            if exit_i >= len(self.pruning_mode):
                masks_by_exit[exit_i] = {}
                continue
            if str(self.pruning_mode[exit_i]).lower() not in self._STRUCTURED_PRUNING_MODES:
                masks_by_exit[exit_i] = {}
                continue
            if float(keep) >= 0.999:
                masks_by_exit[exit_i] = {}
                continue
            snip_exits.append((exit_i, float(keep)))
        snip_exits_sorted = sorted(snip_exits, key=lambda x: x[1])
        print(f"{tag}width order: {[(e, f'{w:.3f}') for e, w in snip_exits_sorted]}")

        nested = build_nested_gru_unit_masks(
            scores,
            [(exit_i, keep, int(self.blks_to_exit[exit_i])) for exit_i, keep in snip_exits_sorted],
        )
        for exit_i, keep in snip_exits_sorted:
            mask = nested.get(exit_i, {})
            masks_by_exit[exit_i] = mask
            layer_to = int(self.blks_to_exit[exit_i])
            print(f"{tag}exit {exit_i} (w={keep:.3f}, layers 0..{layer_to}): "
                  f"kept={[len(mask.get(f'gru_layers.{k}', [])) for k in range(min(layer_to+1, n_layers))]}")

        for k in range(n_layers):
            sets = [set(masks_by_exit[e].get(f"gru_layers.{k}", []))
                    for e, _ in snip_exits_sorted if f"gru_layers.{k}" in masks_by_exit[e]]
            for a, b in zip(sets, sets[1:]):
                if not a.issubset(b):
                    logger.warning(f"{tag}NESTING VIOLATION at layer {k}: {len(a)}-set not subset of {len(b)}-set")

        try:
            self.ckp._snip_masks_by_exit = copy.deepcopy(masks_by_exit)
            logger.info(f"[SNIP-GRU] Forwarded {len(masks_by_exit)} exit masks to ckp")
        except Exception as e:
            logger.warning(f"[SNIP-GRU] forward to ckp failed: {e}")
        try:
            for _ei, _m in masks_by_exit.items():
                if isinstance(_m, dict) and _m:
                    self.ckp.save(f"snip/exit_{_ei}.pkl", _m, sync_to_cloud=False)
            logger.info(f"[GRU] saved masks for exits "
                        f"{sorted(k for k, v in masks_by_exit.items() if v)}")
        except Exception as e:
            logger.warning(f"[GRU] persist failed: {e}")
        return masks_by_exit

    def _compute_central_masks_for_exits_vit(self) -> Dict[int, Dict[str, List[int]]]:
        from src.models.vit_prune_utils import (
            compute_snip_unit_scores_vit_blocks, build_nested_vit_masks,
        )

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        net_args["no_of_exits"] = len(self.blks_to_exit)
        net_args["blks_to_exit"] = list(self.blks_to_exit)
        model = arch_fn(device="cpu", **net_args)
        n_blocks = len(model.blocks)

        self._ensure_server_val()
        valloader = self._server_val_loader
        try:
            n_batches = len(valloader)
        except TypeError:
            n_batches = None
        used = self._central_snip_batches if n_batches is None else min(self._central_snip_batches, n_batches)
        tag = "[SERVER][SNIP-VIT][GLOBAL] "
        print(f"{tag}per-block head+mlp saliency | blocks={n_blocks} batches_used={used}/{n_batches}")
        scores = compute_snip_unit_scores_vit_blocks(
            model, valloader, nn.CrossEntropyLoss(), exit_id=-1,
            device="cpu", num_batches=max(8, int(used)), log_prefix=tag,
        )

        snip_exits = []
        masks_by_exit: Dict[int, Dict[str, List[int]]] = {}
        for exit_i, keep in enumerate(self.width_scaling):
            if exit_i >= len(self.pruning_mode):
                masks_by_exit[exit_i] = {}
                continue
            if str(self.pruning_mode[exit_i]).lower() not in self._STRUCTURED_PRUNING_MODES:
                masks_by_exit[exit_i] = {}
                continue
            if float(keep) >= 0.999:
                masks_by_exit[exit_i] = {}
                continue
            snip_exits.append((exit_i, float(keep)))
        snip_exits_sorted = sorted(snip_exits, key=lambda x: x[1])
        print(f"{tag}width order: {[(e, f'{w:.3f}') for e, w in snip_exits_sorted]}")

        nested = build_nested_vit_masks(
            scores,
            [(exit_i, keep, int(self.blks_to_exit[exit_i])) for exit_i, keep in snip_exits_sorted],
            head_dim=int(model.embed_dim // model.num_heads),
            full_num_heads=int(model.num_heads),
        )
        for exit_i, keep in snip_exits_sorted:
            mask = nested.get(exit_i, {})
            masks_by_exit[exit_i] = mask
            block_to = int(self.blks_to_exit[exit_i])
            print(f"{tag}exit {exit_i} (w={keep:.3f}, blocks 0..{block_to}): "
                  f"attn_kept={[len(mask.get(f'blocks.{b}.attn', [])) for b in range(min(block_to+1, n_blocks))]} "
                  f"mlp_kept={[len(mask.get(f'blocks.{b}.mlp', [])) for b in range(min(block_to+1, n_blocks))]}")

        for b in range(n_blocks):
            for sub in ("attn", "mlp"):
                key = f"blocks.{b}.{sub}"
                sets = [set(masks_by_exit[e].get(key, []))
                        for e, _ in snip_exits_sorted if key in masks_by_exit[e]]
                for a, c in zip(sets, sets[1:]):
                    if not a.issubset(c):
                        logger.warning(f"{tag}NESTING VIOLATION at {key}: {len(a)}-set not subset of {len(c)}-set")

        try:
            self.ckp._snip_masks_by_exit = copy.deepcopy(masks_by_exit)
            logger.info(f"[SNIP-VIT] Forwarded {len(masks_by_exit)} exit masks to ckp")
        except Exception as e:
            logger.warning(f"[SNIP-VIT] forward to ckp failed: {e}")
        try:
            for _ei, _m in masks_by_exit.items():
                if isinstance(_m, dict) and _m:
                    self.ckp.save(f"snip/exit_{_ei}.pkl", _m, sync_to_cloud=False)
            logger.info(f"[VIT] saved masks for exits "
                        f"{sorted(k for k, v in masks_by_exit.items() if v)}")
        except Exception as e:
            logger.warning(f"[VIT] persist failed: {e}")
        return masks_by_exit

    def _compute_central_masks_for_exits(self) -> Dict[int, Dict[str, List[int]]]:
        if self._arch_is_recurrent():
            return self._compute_central_masks_for_exits_gru()
        if self._arch_is_vit():
            return self._compute_central_masks_for_exits_vit()
        global_scores = self._compute_global_snip_scores()

        try:
            _hyst = float(__import__("os").environ.get("SNOWFL_SNIP_RESCORE_HYST", "0") or 0)
        except Exception:
            _hyst = 0.0
        if _hyst > 0 and getattr(self, "_snip_masks_by_exit", None):
            try:
                global_scores = {k: v.clone() for k, v in global_scores.items()}
                _prev = self._snip_masks_by_exit
                _widest = max(_prev.keys(), key=lambda e: sum(len(v) for v in _prev[e].values()))
                _boosted = 0
                for _ln, _idx in _prev[_widest].items():
                    if _ln in global_scores and _idx:
                        _sc = global_scores[_ln]
                        _ii = [i for i in _idx if 0 <= int(i) < _sc.numel()]
                        if _ii:
                            _sc[_ii] = _sc[_ii] * (1.0 + _hyst)
                            _boosted += len(_ii)
                print(f"[SNIP][RESCORE-HYST] incumbent boost h={_hyst} applied to {_boosted} channels "
                      f"(widest exit {_widest}) -- init-anchored rescore")
            except Exception as _hy_e:
                print(f"[SNIP][RESCORE-HYST] failed ({_hy_e}); proceeding without hysteresis")

        _perexit_scores = None
        if __import__("os").environ.get("SNOWFL_SNIP_PEREXIT", "0") == "1":
            try:
                _perexit_scores = self._compute_perexit_snip_scores()
                print("[SERVER][SNIP][PEREXIT] using per-exit geometry-matched scores "
                      "(each exit ranked on its OWN sub-network; nesting via base_mask)")
            except Exception as _pe_err:
                print(f"[SERVER][SNIP][PEREXIT] FAILED ({_pe_err}); "
                      f"falling back to single global scores")
                _perexit_scores = None

        if not getattr(self, "_has_synflow", False):
            self._ensure_server_val()

        arch_fn = get_func_from_config(self.net_config)
        masks_by_exit: Dict[int, Dict[str, List[int]]] = {}

        self._gb_stage_mult = None
        if (__import__("os").environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0"):
            try:
                from src.models.snip_utils import compute_stage_saliency_mult
                _na_full = copy.deepcopy(self.net_config.args)
                _na_full["width_scale"] = 1.0
                _full_model = arch_fn(device="cpu", **_na_full)
                self._gb_stage_mult = compute_stage_saliency_mult(_full_model, global_scores)
                print(f"[SERVER][SNIP][GLOBAL-BUDGET] per-stage saliency mult m_s={self._gb_stage_mult} "
                      f"(width_s = clip(W*m_s, floor, 1); param-fair non-uniform reallocation)")
            except Exception as _gbe:
                print(f"[SERVER][SNIP][GLOBAL-BUDGET] stage-mult compute FAILED: {_gbe}")
                raise

        print(f"[SERVER][PRUNE]Computing NESTED masks (progressive base updating)")

        snip_exits = []
        for exit_i, keep in enumerate(self.width_scaling):
            if exit_i >= len(self.pruning_mode):
                masks_by_exit[exit_i] = {}
                continue
            if str(self.pruning_mode[exit_i]).lower() not in self._STRUCTURED_PRUNING_MODES:
                masks_by_exit[exit_i] = {}
                continue
            if float(keep) >= 0.999:
                logger.info(f"[SERVER][PRUNE] exit {exit_i}: keep~1.0 -> skip")
                masks_by_exit[exit_i] = {}
                continue
            snip_exits.append((exit_i, float(keep)))

        snip_exits_sorted = sorted(snip_exits, key=lambda x: x[1])
        print(f"[SERVER][SNIP]Width order: {[(e, f'{w:.3f}') for e, w in snip_exits_sorted]}")

        base_mask_per_layer: Dict[str, List[int]] = {}

        for exit_i, keep in snip_exits_sorted:
            net_args = copy.deepcopy(self.net_config.args)
            blk_to = self.blks_to_exit[exit_i]
            net_args["depth"] = blk_to + 1
            net_args["blks_to_exit"] = self.blks_to_exit[:exit_i + 1]
            net_args["no_of_exits"] = exit_i + 1
            net_args["width_scale"] = 1.0

            model = arch_fn(device="cpu", **net_args)

            tag = f"[SERVER][SNIP][exit {exit_i}] "
            print(f"{tag}width={float(keep):.3f}")

            _score_src = (_perexit_scores.get(exit_i, global_scores)
                          if _perexit_scores is not None else global_scores)

            exit_scores = {}
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Conv2d) and name in _score_src:
                    exit_scores[name] = _score_src[name]

            if not base_mask_per_layer:
                _per_layer_glb = __import__("os").environ.get("SNOWFL_SNIP_BUDGET", "").lower() == "global"
                if self._gb_stage_mult or _per_layer_glb:
                    print(f"{tag}FIRST exit (global-budget) - budget via _extend_mask_nested")
                    mask = self._extend_mask_nested(exit_scores, keep_ratio=float(keep), model=model,
                                                    base_mask={}, global_scores=_score_src)
                else:
                    print(f"{tag}FIRST exit - computing base masks")
                    mask = create_resnet_channel_masks(exit_scores, keep_ratio=float(keep), model=model)
            else:
                print(f"{tag}EXTENDING base masks (progressive nesting)")
                mask = self._extend_mask_nested(
                    exit_scores,
                    keep_ratio=float(keep),
                    model=model,
                    base_mask=base_mask_per_layer,
                    global_scores=_score_src,
                )

            if __import__("os").environ.get("SNOWFL_SNIP_FORCE_SCALE_MASK", "0") == "1":
                _fsm = {}
                for _n, _m in model.named_modules():
                    if isinstance(_m, nn.Conv2d) and not _n.startswith("exit_heads"):
                        _oc = int(_m.out_channels)
                        _fsm[_n] = list(range(max(1, int(float(keep) * _oc))))
                mask = _fsm
                print(f"{tag}[FORCE-SCALE-MASK] exit {exit_i}: mask := scale prefix "
                      f"range(floor({float(keep):.3f}*C)) for {len(_fsm)} trunk convs")

            for layer_name, indices in mask.items():
                base_mask_per_layer[layer_name] = sorted(int(i) for i in indices)

            masks_by_exit[exit_i] = {k: [int(i) for i in v] for k, v in mask.items()}

            _gb_on = (
                __import__("os").environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0"
                or __import__("os").environ.get("SNOWFL_SNIP_BUDGET", "").strip().lower() == "global"
            )
            if _gb_on:
                try:
                    from src.models.snip_utils import hard_prune_resnet as _hpr_d3
                    _pruned_d3 = _hpr_d3(model, {k: list(v) for k, v in mask.items()}, width_scale=float(keep))
                    _ns_d3 = dict(self._narrow_shapes_by_exit.get(exit_i, {}))
                    _n_upd = 0
                    for _k, _v in _pruned_d3.state_dict().items():
                        if (_k.startswith("exit_heads.") or (".fc." in _k)) and _ns_d3.get(_k) != tuple(_v.shape):
                            _ns_d3[_k] = tuple(_v.shape); _n_upd += 1
                    self._narrow_shapes_by_exit[exit_i] = _ns_d3
                    print(f"{tag}[SNIP][D3] rebuilt {_n_upd} head/fc narrow-shapes from mask geometry "
                          f"(global-budget tap width)")
                except Exception as _d3e:
                    print(f"{tag}[SNIP][D3] head-shape rebuild FAILED: {_d3e}")
                    raise

            try:
                _c1 = sorted(int(i) for i in masks_by_exit[exit_i].get("conv1", []))
                _pref = (_c1 == list(range(len(_c1))))
                _full = (len(_c1) == int(getattr(getattr(model, "conv1", None), "out_channels", -1)))
                _has = ("conv1" in exit_scores) and (exit_scores.get("conv1") is not None)
                _forced = (__import__("os").environ.get("SNOWFL_SNIP_FORCE_SCALE_MASK", "0") == "1")
                if _forced:
                    _verdict = "OK: FORCED to scale prefix (intended A/B)"
                elif _full:
                    _verdict = "OK: full width (trivial prefix, budget kept this layer whole)"
                elif (not _has or _pref):
                    _verdict = "BROKEN: SNIP==scale prefix!"
                else:
                    _verdict = "OK: real saliency"
                print(f"{tag}[SNIP-CHECK] exit{exit_i} conv1 k={len(_c1)} keep={_c1[:14]} "
                      f"score={'present(saliency)' if _has else 'MISSING(fallback=prefix==scale!)'} "
                      f"is_prefix={_pref} -> {_verdict}")
            except Exception:
                pass

            print(f"{tag}Built mask: {len(mask)} layers, {sum(len(v) for v in mask.values())} kept channels total")
            for layer_name in ["conv1", "layers.0.0.conv1", "layers.0.0.conv2"]:
                if layer_name in mask:
                    kept = mask[layer_name]
                    print(f"{tag}  {layer_name}: kept {len(kept)} -> {kept[:10]}{'...' if len(kept) > 10 else ''}")

            stage_idx = sorted(mask.get("conv1", []))
            id_ok, id_fail = 0, 0
            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Conv2d):
                    continue
                if "downsample" in name:
                    stage_idx = sorted(mask.get(name, stage_idx))
                elif name.endswith(".conv2"):
                    block_name = name.rsplit(".conv2", 1)[0]
                    block_mod = dict(model.named_modules()).get(block_name)
                    if block_mod and getattr(block_mod, "downsample", None) is None:
                        c2_idx = sorted(mask.get(name, []))
                        if c2_idx == stage_idx:
                            id_ok += 1
                        else:
                            id_fail += 1
                            print(f"{tag}WARNING IDENTITY MISMATCH: {name}: mask={c2_idx[:5]}.. != stage={stage_idx[:5]}..")
                    elif block_mod and getattr(block_mod, "downsample", None) is not None:
                        stage_idx = sorted(mask.get(name, stage_idx))

            if id_fail == 0:
                print(f"{tag}OK All {id_ok} identity blocks have conv2 == stage_width_idx")
            else:
                print(f"{tag}FAIL {id_fail}/{id_ok + id_fail} identity blocks MISMATCHED!")

            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Conv2d) or "downsample.0" not in name:
                    continue
                block_prefix = name.replace(".downsample.0", "")
                c2_name = block_prefix + ".conv2"
                if c2_name in mask and name in mask:
                    if sorted(mask[c2_name]) != sorted(mask[name]):
                        print(f"{tag}FAIL PROJ MISMATCH: {c2_name}={sorted(mask[c2_name])[:5]}.. "
                              f"vs {name}={sorted(mask[name])[:5]}..")
                    else:
                        print(f"{tag}OK PROJ OK: {c2_name} == {name} ({len(mask[name])} ch)")

        self._verify_backbone_consistency(masks_by_exit)
        self._verify_nested_masks(masks_by_exit)

        try:
            self.ckp._snip_masks_by_exit = copy.deepcopy(masks_by_exit)
            logger.info(f"[SNIP] Forwarded {len(masks_by_exit)} exit masks to ckp for eval access")
        except Exception as e:
            logger.warning(f"[SNIP] Failed to forward masks to ckp: {e}")

        try:
            for _ei, _m in masks_by_exit.items():
                if isinstance(_m, dict) and _m:
                    self.ckp.save(f"snip/exit_{_ei}.pkl", _m, sync_to_cloud=False)
            logger.info(f"saved SNIP masks for exits "
                        f"{sorted(k for k, v in masks_by_exit.items() if v)} to snip/")
        except Exception as e:
            logger.warning(f"mask persist failed: {e}")

        import os as _os_fp
        if _os_fp.environ.get("SNOWFL_SNIP_LAYERWISE_PREFIX", "0") != "0":
            _nconv = 0
            for _ei, _m in masks_by_exit.items():
                if isinstance(_m, dict):
                    for _k in list(_m.keys()):
                        _cnt = len(_m[_k])
                        if _cnt > 0:
                            _m[_k] = list(range(_cnt))
                            _nconv += 1
            print(f"[SERVER][SNIP] FRANKLE-PREFIX: per-layer counts preserved, "
                  f"within-layer set -> contiguous prefix ({_nconv} keys across "
                  f"{len(masks_by_exit)} exits)")
            if _os_fp.environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") == "0":
                print("=" * 78)
                print("[SERVER][SNIP][!!! WARNING !!!] THIS 'snip' RUN RESOLVES TO A UNIFORM "
                      "PREFIX == 'scale' BY CONSTRUCTION.")
                print("[SERVER][SNIP][!!! WARNING !!!] LAYERWISE_PREFIX=1 + GLOBAL_BUDGET=0 => "
                      "per-layer counts == floor(width*C) == scale's uniform width.")
                print("[SERVER][SNIP][!!! WARNING !!!] The reported numbers are NOT real-saliency "
                      "SNIP; they are scale's subnet. This is method-fidelity, not accuracy.")
                print("[SERVER][SNIP][!!! WARNING !!!] FOR REAL SNIP: set "
                      "SNOWFL_SNIP_GLOBAL_BUDGET=1 (non-uniform per-stage counts) OR "
                      "SNOWFL_SNIP_LAYERWISE_PREFIX=0 (scattered saliency selection).")
                print("=" * 78)
            try:
                self.ckp._snip_masks_by_exit = copy.deepcopy(masks_by_exit)
            except Exception:
                pass
            try:
                for _ei, _m in masks_by_exit.items():
                    if isinstance(_m, dict) and _m:
                        self.ckp.save(f"snip/exit_{_ei}.pkl", _m, sync_to_cloud=False)
            except Exception:
                pass

        self._log_snip_mask_nesting(tag="[compute]", masks=masks_by_exit)
        return masks_by_exit

    def _extend_mask_nested(
        self,
        exit_scores: Dict[str, torch.Tensor],
        keep_ratio: float,
        model: nn.Module,
        base_mask: Dict[str, List[int]],
        global_scores: Dict[str, torch.Tensor],
    ) -> Dict[str, List[int]]:
        nm2mod = dict(model.named_modules())
        mask: Dict[str, List[int]] = {}

        import os as _os_glb
        self._gb_layer_counts = getattr(self, "_gb_layer_counts", None)
        if _os_glb.environ.get("SNOWFL_SNIP_BUDGET", "").lower() == "global":
            _nfree_gb = sum(1 for _nmg, _mg in nm2mod.items()
                            if isinstance(_mg, nn.Conv2d) and (_nmg == "conv1" or _nmg.endswith(".conv1"))
                            and not _nmg.startswith("exit_heads"))
            _kr = (round(float(keep_ratio), 6), int(_nfree_gb))
            _cache = getattr(self, "_gb_layer_count_cache", None)
            if _cache is None:
                _cache = {}; self._gb_layer_count_cache = _cache
            if _kr not in _cache:
                from src.models.snip_utils import compute_global_layer_budget
                _minfrac = float(_os_glb.environ.get("SNOWFL_SNIP_BUDGET_MINFRAC", "0.10"))
                def _stage_hw(_nm):
                    if _nm.startswith("layers."):
                        try:
                            _s = int(_nm.split(".")[1])
                        except Exception:
                            _s = 0
                        return [32, 16, 8][_s] if 0 <= _s <= 2 else 32
                    return 32
                _true_b = _os_glb.environ.get("SNOWFL_SNIP_BUDGET_TRUE", "0") == "1"
                _meta = []
                for _nm3, _m3 in nm2mod.items():
                    if not isinstance(_m3, nn.Conv2d):
                        continue
                    if _nm3.startswith("exit_heads"):
                        continue
                    _is_free = (_nm3 == "conv1" or _nm3.endswith(".conv1"))
                    if _true_b and _nm3 == "conv1":
                        _is_free = False
                    if not _is_free:
                        continue
                    _cin = int(_m3.in_channels); _kh, _kw = (_m3.kernel_size
                        if isinstance(_m3.kernel_size, tuple) else (_m3.kernel_size, _m3.kernel_size))
                    _sc3 = exit_scores.get(_nm3, global_scores.get(_nm3))
                    _oc3 = int(_m3.out_channels)
                    if _sc3 is None:
                        _sc3 = torch.ones(_oc3)
                    _hw = _stage_hw(_nm3); _hw2 = float(_hw * _hw)
                    if _true_b:
                        _c2 = nm2mod.get(_nm3[:-len("conv1")] + "conv2")
                        _cout = int(getattr(_c2, "out_channels", _oc3))
                        _win = max(1, int(float(keep_ratio) * _cin))
                        _wout = max(1, int(float(keep_ratio) * _cout))
                        _meta.append((_nm3, _oc3, float(_hw2 * (_kh * _kw * (_win + _wout) + 3)), _sc3))
                    else:
                        _meta.append((_nm3, _oc3, float(_hw2 * _kh * _kw * _cin), _sc3))
                if _true_b:
                    _xfl = {n: len(base_mask[n]) for (n, _o, _p, _s) in _meta if n in (base_mask or {})}
                    _cache[_kr] = compute_global_layer_budget(_meta, keep_ratio=float(keep_ratio),
                                                              min_frac=_minfrac, strict=True,
                                                              extra_floors=_xfl)
                else:
                    _cache[_kr] = compute_global_layer_budget(_meta, keep_ratio=float(keep_ratio),
                                                              min_frac=_minfrac)
                _gc = _cache[_kr]
                _uni = {n: max(1, int(__import__("math").floor(float(keep_ratio) * oc)))
                        for (n, oc, _pw, _s) in _meta}
                _ndiff = sum(1 for n in _gc if int(_gc[n]) != int(_uni.get(n, -1)))
                print(f"[SERVER][SNIP][NONUNIF][ACTIVE] per-LAYER global budget WIRED into mask "
                      f"build: keep_ratio={keep_ratio:.3f} free_layers={len(_gc)} "
                      f"n_layers_differ_from_uniform={_ndiff}")
            self._gb_layer_counts = _cache[_kr]
        else:
            self._gb_layer_counts = None

        _gb_mult = getattr(self, "_gb_stage_mult", None)
        _gb_floor = 0.30
        def _stage_of(_nm: str) -> int:
            if _nm.startswith("layers."):
                try:
                    return int(_nm.split(".")[1])
                except Exception:
                    return 0
            return 0
        _gb_eff = None
        if _gb_mult:
            import numpy as _np
            _fsm = getattr(self, "_full_stage_map", None)
            if _fsm is None:
                _fsm = {}
                for _gk, _gv in global_scores.items():
                    if _gk.startswith("layers.") and _gk.endswith(".conv1"):
                        try:
                            _st = int(_gk.split(".")[1])
                        except Exception:
                            continue
                        if _st not in _fsm:
                            _fsm[_st] = [int(_gv.numel()), 0]
                        _fsm[_st][1] += 1
                self._full_stage_map = _fsm
                if _fsm:
                    print("[SERVER][SNIP][GB-PARFAIR] full-model stage map (C,n_blocks) per stage "
                          "[param-parity basis, shared by ALL exits]: "
                          + str({s: tuple(_fsm[s]) for s in sorted(_fsm)}))
            _sinfo = _fsm
            if _sinfo:
                _sts = sorted(_sinfo.keys())
                _Cs = _np.array([_sinfo[s][0] for s in _sts], dtype=float)
                _ns = _np.array([_sinfo[s][1] for s in _sts], dtype=float)
                _w = _ns * _Cs ** 2
                _r = _np.clip(_np.array([keep_ratio * float(_gb_mult.get(s, 1.0)) for s in _sts]),
                              _gb_floor, 1.0)
                _tgt = float((_w * keep_ratio ** 2).sum())
                for _ in range(12):
                    if abs(float((_w * _r ** 2).sum()) - _tgt) / max(1e-9, _tgt) < 0.005:
                        break
                    _free = (_r > _gb_floor + 1e-6) & (_r < 0.999)
                    if not _free.any():
                        break
                    _num = _tgt - float((_w[~_free] * _r[~_free] ** 2).sum())
                    _den = float((_w[_free] * _r[_free] ** 2).sum())
                    if _num <= 0 or _den <= 1e-9:
                        break
                    _r[_free] = _np.clip(_r[_free] * _np.sqrt(_num / _den), _gb_floor, 1.0)
                _cur_ob = float((_w * _r ** 2).sum())
                if _cur_ob > _tgt * 1.005:
                    _r = _np.clip(_r * _np.sqrt(_tgt / max(1e-9, _cur_ob)), _gb_floor, 1.0)
                _gb_eff = {int(_sts[i]): float(_r[i]) for i in range(len(_sts))}
                print(f"[SERVER][SNIP][GB-PARFAIR] keep={keep_ratio:.3f} per_stage_eff="
                      f"{[round(float(x),3) for x in _r]} parity={float((_w*_r**2).sum())/max(1e-9,_tgt):.3f}")

        def _eff_keep(_nm: str) -> float:
            if not _gb_mult:
                return float(keep_ratio)
            if _gb_eff is not None:
                return float(_gb_eff.get(_stage_of(_nm), keep_ratio))
            _m = float(_gb_mult.get(_stage_of(_nm), 1.0))
            return float(min(1.0, max(_gb_floor, keep_ratio * _m)))

        def _extend_or_topk(name: str, out_channels: int) -> List[int]:
            _glc = getattr(self, "_gb_layer_counts", None)
            if _glc is not None and name in _glc:
                target_k = max(1, min(int(_glc[name]), int(out_channels)))
            else:
                target_k = max(1, math.floor(_eff_keep(name) * out_channels))
            import os as _os
            if _os.environ.get("SNOWFL_SNIP_PREFIX", "") == "1":
                return list(range(min(target_k, out_channels)))

            if _os.environ.get("SNOWFL_SNIP_RANDOM_SELECT", "0") == "1":
                _k = max(1, min(int(target_k), int(out_channels)))
                _g = torch.Generator()
                _g.manual_seed(1234 + (hash(name) & 0x7FFFFFFF) + int(out_channels) * 1000003)
                _perm = torch.randperm(int(out_channels), generator=_g)[:_k].tolist()
                return sorted(int(i) for i in _perm)

            scores = exit_scores.get(name)
            if scores is None:
                scores = global_scores.get(name)
            if scores is None:
                scores = torch.ones(out_channels)
            scores = scores.float().detach().cpu()

            _roll_on = (_os.environ.get("SNOWFL_SNIP_ROLL", "0") == "1")
            if _roll_on:
                _k = max(1, min(int(target_k), int(out_channels)))
                _ranked = sorted(range(int(out_channels)),
                                 key=lambda i: (float(scores[i]), -i), reverse=True)
                if _k >= int(out_channels):
                    return sorted(int(i) for i in _ranked[:_k])
                _frac = float(_os.environ.get("SNOWFL_SNIP_ROLL_FRAC", "0.5"))
                _frac = min(0.95, max(0.0, _frac))
                _n_core = int(math.floor((1.0 - _frac) * _k))
                _n_core = max(0, min(_k - 1, _n_core)) if _k > 1 else _k
                _n_roll = _k - _n_core
                core = list(_ranked[:_n_core])
                pool = list(_ranked[_n_core:])
                _round = int(getattr(self, "_snip_roll_round", 0))
                _period = max(1, int(self._snip_refresh_every) if int(self._snip_refresh_every) > 0 else 1)
                _step = (_round // _period) + (hash(name) & 0x3)
                _plen = len(pool)
                if _plen == 0 or _n_roll <= 0:
                    chosen = core
                else:
                    _off = (_step * _n_roll) % _plen
                    _win = [pool[(_off + j) % _plen] for j in range(_n_roll)]
                    chosen = core + _win
                chosen = sorted(int(i) for i in chosen[:_k])
                if name in base_mask:
                    base_indices = set(base_mask[name])
                    if int(target_k) <= len(base_indices):
                        return sorted(base_indices)
                    need = int(target_k) - len(base_indices)
                    extra = [i for i in chosen if i not in base_indices]
                    if len(extra) < need:
                        for i in _ranked:
                            if i not in base_indices and i not in extra:
                                extra.append(int(i))
                                if len(extra) >= need:
                                    break
                    return sorted(base_indices | set(extra[:need]))
                return chosen

            if name in base_mask:
                base_indices = set(base_mask[name])
                if target_k <= len(base_indices):
                    return sorted(base_indices)

                remaining = [i for i in range(out_channels) if i not in base_indices]
                if remaining:
                    remaining_scored = sorted(remaining, key=lambda i: (float(f"{float(scores[i]):.5e}"), -i), reverse=True)
                    n_to_add = target_k - len(base_indices)
                    return sorted(base_indices | set(remaining_scored[:n_to_add]))
                return sorted(base_indices)
            else:
                _k = min(target_k, out_channels)
                _order = sorted(range(int(out_channels)),
                                key=lambda i: (float(f"{float(scores[i]):.5e}"), -i), reverse=True)
                return sorted(int(i) for i in _order[:_k])


        if hasattr(model, "conv1") and isinstance(model.conv1, nn.Conv2d):
            stem_idx = _extend_or_topk("conv1", model.conv1.out_channels)
            mask["conv1"] = stem_idx
            stage_width_idx = list(stem_idx)
        else:
            stage_width_idx = list(base_mask.get("conv1", []))

        for s_idx, stage in enumerate(getattr(model, "layers", [])):
            for b_idx, block in enumerate(stage):
                c1_name = f"layers.{s_idx}.{b_idx}.conv1"
                c2_name = f"layers.{s_idx}.{b_idx}.conv2"
                is_proj = (getattr(block, "downsample", None) is not None)
                ds_name = f"layers.{s_idx}.{b_idx}.downsample.0" if is_proj else None

                if hasattr(block, "conv1") and isinstance(block.conv1, nn.Conv2d):
                    mask[c1_name] = _extend_or_topk(c1_name, block.conv1.out_channels)

                if hasattr(block, "conv2") and isinstance(block.conv2, nn.Conv2d):
                    if is_proj:
                        c2_idx = _extend_or_topk(c2_name, block.conv2.out_channels)
                        mask[c2_name] = c2_idx
                        mask[ds_name] = list(c2_idx)
                        stage_width_idx = list(c2_idx)
                    else:
                        mask[c2_name] = list(stage_width_idx)

        return mask

    def _verify_nested_masks(self, masks_by_exit: Dict[int, Dict[str, List[int]]]):
        exits_by_width = sorted(
            [(e, float(self.width_scaling[e])) for e in masks_by_exit if masks_by_exit[e]],
            key=lambda x: x[1]
        )

        violations = 0
        for i in range(len(exits_by_width) - 1):
            narrow_exit, narrow_width = exits_by_width[i]
            wide_exit, wide_width = exits_by_width[i + 1]

            narrow_mask = masks_by_exit[narrow_exit]
            wide_mask = masks_by_exit[wide_exit]

            shared_layers = set(narrow_mask.keys()) & set(wide_mask.keys())
            for layer in shared_layers:
                narrow_set = set(narrow_mask[layer])
                wide_set = set(wide_mask[layer])
                if not narrow_set.issubset(wide_set):
                    violations += 1
                    missing = narrow_set - wide_set
                    logger.warning(f"NESTING VIOLATION: {layer} exit{narrow_exit}({narrow_width:.2f}) "
                                   f"not subset of exit{wide_exit}({wide_width:.2f}), missing {len(missing)} channels")

        if violations == 0:
            print(f"OK All SNIP masks properly nested (wider exits are supersets)")

    def _verify_backbone_consistency(self, masks_by_exit: Dict[int, Dict[str, List[int]]]):
        from collections import defaultdict
        by_ratio = defaultdict(list)
        for exit_i, mask in masks_by_exit.items():
            if mask:
                ratio = float(self.width_scaling[exit_i])
                by_ratio[ratio].append(exit_i)

        for ratio, exits in by_ratio.items():
            if len(exits) < 2:
                continue
            base_mask = masks_by_exit[exits[0]]
            for other_exit in exits[1:]:
                other_mask = masks_by_exit[other_exit]
                shared_keys = set(base_mask.keys()) & set(other_mask.keys())
                mismatches = sum(1 for k in shared_keys if sorted(base_mask[k]) != sorted(other_mask[k]))
                if mismatches == 0:
                    print(f"OK: Exits {exits} (ratio={ratio}) have IDENTICAL backbone masks")
                else:
                    logger.warning(f"{mismatches} mismatches between exits {exits}")

    def _log_mask_hash(self, tag):
        try:
            import hashlib as _hl, json as _js
            _m = getattr(self, "_snip_masks_by_exit", None) or {}
            _hs = {int(e): _hl.md5(_js.dumps({k: sorted(map(int, v)) for k, v in sorted(_m[e].items())},
                                             sort_keys=True).encode()).hexdigest()[:10] for e in sorted(_m)}
            print(f"[SNIP][MASK-HASH][{tag}] {_hs}")
        except Exception as _mh_e:
            print(f"[SNIP][MASK-HASH][{tag}] failed: {_mh_e}")

    def _log_snip_mask_nesting(self, tag: str = "", masks=None) -> None:
        try:
            mbe = masks if masks is not None else (getattr(self, "_snip_masks_by_exit", {}) or {})
            exits = sorted(int(e) for e in mbe.keys())
            if len(exits) < 2:
                return
            shallow = mbe.get(exits[0], {}) or {}
            all_keys = sorted(k for k in shallow.keys() if k not in ("__meta__",))
            total, ok_n, bad = 0, 0, []
            for k in all_keys:
                prev, knest = None, True
                for e in exits:
                    ch = sorted(int(x) for x in (mbe.get(e, {}) or {}).get(k, []))
                    if not ch:
                        continue
                    if prev is not None and not set(prev).issubset(set(ch)):
                        knest = False
                    prev = ch
                total += 1
                if knest:
                    ok_n += 1
                else:
                    bad.append(k)
            logger.info(f"[SNIP-LOG]{tag} NESTING SUMMARY: {ok_n}/{total} keys nested across exits {exits}"
                        + (f" | VIOLATIONS({len(bad)}): {bad[:12]}" if bad else " | ALL NESTED"))
            for k in (all_keys[:3] + [b for b in bad[:5] if b not in all_keys[:3]]):
                parts = []
                for e in exits:
                    ch = sorted(int(x) for x in (mbe.get(e, {}) or {}).get(k, []))
                    if ch:
                        parts.append(f"e{e}={ch[:8]}({len(ch)})")
                logger.info(f"[SNIP-LOG]{tag} NESTING {k}: " + " ".join(parts))
        except Exception as _e:
            logger.info(f"[SNIP-LOG]{tag} nesting check failed: {_e}")

    def _get_mask_for_exit(self, exit_i: int) -> Dict[str, List[int]]:
        if not getattr(self, "_snip_any", False):
            return {}

        if exit_i >= len(self.pruning_mode) or str(self.pruning_mode[exit_i]).lower() != "snip":
            self._snip_mask_cache.setdefault(exit_i, {})
            return self._snip_mask_cache[exit_i]

        keep_ratio = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
        if keep_ratio >= 0.999:
            self._snip_mask_cache.setdefault(exit_i, {})
            return self._snip_mask_cache[exit_i]


        if exit_i in getattr(self, "_snip_masks_by_exit", {}):
            mask = self._snip_masks_by_exit[exit_i]
            conv1_ch = len(mask.get('conv1', [])) if 'conv1' in mask else -1
            logger.info(f"[SNIP]_get_mask_for_exit({exit_i}): from _snip_masks_by_exit, conv1={conv1_ch} ch")
            return mask

        if exit_i in self._snip_mask_cache:
            mask = self._snip_mask_cache[exit_i]
            conv1_ch = len(mask.get('conv1', [])) if mask and 'conv1' in mask else -1
            logger.info(f"[SNIP]_get_mask_for_exit({exit_i}): from cache, conv1={conv1_ch} ch")
            return mask

        logger.info(f"[SNIP]_get_mask_for_exit({exit_i}): computing central masks...")
        self._snip_masks_by_exit = self._compute_central_masks_for_exits()
        self._snip_mask_cache = copy.deepcopy(self._snip_masks_by_exit)
        self._log_mask_hash("init")
        self._log_snip_mask_nesting(tag="[get_mask]")
        mask = self._snip_mask_cache.get(exit_i, {})
        conv1_ch = len(mask.get('conv1', [])) if mask and 'conv1' in mask else -1
        logger.info(f"[SNIP]_get_mask_for_exit({exit_i}): after compute, conv1={conv1_ch} ch")
        return mask

    def _get_or_compute_snip_mask(self, exit_i: int, keep_ratio: Optional[float] = None) -> Dict[str, List[int]]:
        if exit_i in self._snip_mask_cache and self._snip_mask_cache[exit_i]:
            return self._snip_mask_cache[exit_i]

        try:
            kr = float(self.width_scaling[exit_i]) if keep_ratio is None else float(keep_ratio)
        except Exception:
            kr = 1.0
        kr = max(0.0, min(1.0, kr))
        if kr >= 1.0:
            self._snip_mask_cache[exit_i] = {}
            return self._snip_mask_cache[exit_i]

        arch_fn  = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        blk_to   = self.blks_to_exit[exit_i]
        net_args["depth"]          = blk_to + 1
        net_args["blks_to_exit"]   = self.blks_to_exit[: exit_i + 1]
        net_args["no_of_exits"]    = exit_i + 1
        net_args["width_scale"]    = 1.0
        net_args["last_exit_only"] = True

        model = arch_fn(device="cpu", **net_args)

        data_cfg = self.ckp.config.data
        data_cls = get_func_from_config(data_cfg)
        dataset  = data_cls(self.ckp, **data_cfg.args)

        bs = int(getattr(self.ckp.config.app.eval_fn, "batch_size", 32))
        loader = None
        for pool, part in (("server","train"), ("train","train")):
            try:
                loader = dataset.get_dataloader(
                    data_pool=pool, partition=part,
                    batch_size=bs, augment=False, num_workers=0
                )
                break
            except Exception:
                loader = None
        if loader is None:
            raise RuntimeError("[SNIP] No data loader available for SNIP scoring")

        scores = compute_snip_channel_scores(model, loader, nn.CrossEntropyLoss(), device="cpu")
        mask   = create_resnet_channel_masks(scores, keep_ratio=kr, model=model)
        mask   = {k: (v if isinstance(v, list) else list(v)) for k, v in mask.items()}

        self._snip_mask_cache[exit_i] = mask
        logger.info(f"[SNIP] exit {exit_i}: computed in-memory mask with keep_ratio={kr:.3f}, layers={len(mask)}")
        return mask

    def _ensure_full_global(self) -> Parameters:
        arrs = parameters_to_weights(self._last_global_params)
        if len(arrs) != len(self._all_full_keys):
            logger.warning(
                "last_global_params not full (len=%d, expected %d) - resetting to template",
                len(arrs), len(self._all_full_keys)
            )
            self._last_global_params = self._full_template_params
        return self._last_global_params

    def _build_index_map_for_exit_gru(self, exit_i: int) -> Dict[str, Dict[str, List[int]]]:
        from src.models.gru_prune_utils import _gate_rows_for_units
        mask = self._get_mask_for_exit(exit_i)
        if not mask:
            return {}
        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        net_args["depth"]        = self.blks_to_exit[exit_i] + 1
        net_args["no_of_exits"] = exit_i + 1
        net_args["blks_to_exit"] = self.blks_to_exit[: exit_i + 1]
        net = arch_fn(device="cpu", **net_args)
        sd = net.state_dict()

        n_layers = len(net.gru_layers)
        embed_dim = int(net.embedding.embedding_dim)
        keep_per_layer: List[List[int]] = []
        for k in range(n_layers):
            H = int(net.gru_layers[k].hidden_size)
            sel = mask.get(f"gru_layers.{k}")
            keep = sorted(int(i) for i in sel) if sel else list(range(H))
            keep_per_layer.append(keep)

        idxmap: Dict[str, Dict[str, List[int]]] = {}
        for k in range(n_layers):
            H = int(net.gru_layers[k].hidden_size)
            keep = keep_per_layer[k]
            rows = [int(r) for r in _gate_rows_for_units(H, torch.tensor(keep, dtype=torch.long)).tolist()]
            in_prev = list(range(embed_dim)) if k == 0 else keep_per_layer[k - 1]
            wih = f"gru_layers.{k}.weight_ih_l0"
            whh = f"gru_layers.{k}.weight_hh_l0"
            bih = f"gru_layers.{k}.bias_ih_l0"
            bhh = f"gru_layers.{k}.bias_hh_l0"
            if wih in sd:
                idxmap[wih] = {"out_idx": rows, "in_idx": in_prev}
            if whh in sd:
                idxmap[whh] = {"out_idx": rows, "in_idx": list(keep)}
            if bih in sd:
                idxmap[bih] = {"out_idx": rows}
            if bhh in sd:
                idxmap[bhh] = {"out_idx": rows}

        exit_layers = list(getattr(net, "_exit_layers", self.blks_to_exit[: exit_i + 1]))
        for head_i, layer_idx in enumerate(exit_layers):
            li = int(layer_idx)
            if li < 0:
                li = n_layers + li
            if not (0 <= li < n_layers):
                continue
            fcw = f"exit_heads.{head_i}.fc.weight"
            if fcw in sd:
                idxmap[fcw] = {"in_idx": list(keep_per_layer[li])}
            for _suf in ("norm.weight", "norm.bias"):
                _nk = f"exit_heads.{head_i}.{_suf}"
                if _nk in sd:
                    idxmap[_nk] = {"out_idx": list(keep_per_layer[li])}

        _n_tiers = len(getattr(net, "tier_mod", []) or [])
        for g in range(_n_tiers):
            for k in range(n_layers):
                for _p in ("ls", "lb"):
                    _tk = f"tier_mod.{g}.{_p}.{k}"
                    if _tk in sd:
                        idxmap[_tk] = {"out_idx": list(keep_per_layer[k])}
            for head_i, layer_idx in enumerate(exit_layers):
                li = int(layer_idx)
                if li < 0:
                    li = n_layers + li
                if not (0 <= li < n_layers):
                    continue
                for _p in ("es", "eb"):
                    _tk = f"tier_mod.{g}.{_p}.{head_i}"
                    if _tk in sd:
                        idxmap[_tk] = {"out_idx": list(keep_per_layer[li])}

        safe: Dict[str, Dict[str, List[int]]] = {}
        for kkey, spec in idxmap.items():
            W = sd[kkey]
            o = spec.get("out_idx"); i = spec.get("in_idx")
            if W.ndim == 2:
                OC, IC = int(W.shape[0]), int(W.shape[1])
                if o is not None: o = [x for x in o if 0 <= x < OC]
                if i is not None: i = [x for x in i if 0 <= x < IC]
            elif W.ndim == 1 and o is not None:
                C = int(W.shape[0]); o = [x for x in o if 0 <= x < C]
            s2 = {}
            if o is not None: s2["out_idx"] = o
            if i is not None: s2["in_idx"] = i
            if s2:
                safe[kkey] = s2
        logger.info(f"[INDEX_MAP-GRU][exit={exit_i}] kept_per_layer="
                    f"{[len(k) for k in keep_per_layer]} mapped {len(safe)} params")
        return safe

    def _build_index_map_for_exit_vit(self, exit_i: int) -> Dict[str, Dict[str, List[int]]]:
        try:
            mask = self._get_mask_for_exit(exit_i)
            if not mask:
                return {}
            arch_fn  = get_func_from_config(self.net_config)
            net_args = copy.deepcopy(self.net_config.args)
            blk_to   = int(self.blks_to_exit[exit_i])
            net_args["depth"]        = blk_to + 1
            net_args["blks_to_exit"] = self.blks_to_exit[: exit_i + 1]
            net_args["no_of_exits"]  = exit_i + 1
            net_args["width_scale"]  = 1.0
            net = arch_fn(device="cpu", **net_args)
            sd  = net.state_dict()
            dim = int(getattr(net, "embed_dim", 0))
            if dim <= 0:
                return {}
            full = list(range(dim))

            idxmap: Dict[str, Dict[str, List[int]]] = {}
            n_blocks = len(getattr(net, "blocks", []))
            for b in range(n_blocks):
                a_sel = mask.get(f"blocks.{b}.attn")
                if a_sel:
                    keep_a = sorted(int(i) for i in a_sel)
                    for nm in ("q", "k", "v"):
                        wk = f"blocks.{b}.attn.{nm}.weight"
                        bk = f"blocks.{b}.attn.{nm}.bias"
                        if wk in sd: idxmap[wk] = {"out_idx": list(keep_a), "in_idx": list(full)}
                        if bk in sd: idxmap[bk] = {"out_idx": list(keep_a)}
                    pk = f"blocks.{b}.attn.proj.weight"
                    if pk in sd: idxmap[pk] = {"out_idx": list(full), "in_idx": list(keep_a)}
                m_sel = mask.get(f"blocks.{b}.mlp")
                if m_sel:
                    keep_m = sorted(int(i) for i in m_sel)
                    f1w = f"blocks.{b}.mlp.fc1.weight"; f1b = f"blocks.{b}.mlp.fc1.bias"
                    f2w = f"blocks.{b}.mlp.fc2.weight"
                    if f1w in sd: idxmap[f1w] = {"out_idx": list(keep_m), "in_idx": list(full)}
                    if f1b in sd: idxmap[f1b] = {"out_idx": list(keep_m)}
                    if f2w in sd: idxmap[f2w] = {"out_idx": list(full), "in_idx": list(keep_m)}

            safe: Dict[str, Dict[str, List[int]]] = {}
            for kkey, spec in idxmap.items():
                W = sd[kkey]; o = spec.get("out_idx"); i = spec.get("in_idx")
                if W.ndim == 2:
                    OC, IC = int(W.shape[0]), int(W.shape[1])
                    if o is not None: o = [x for x in o if 0 <= x < OC]
                    if i is not None: i = [x for x in i if 0 <= x < IC]
                elif W.ndim == 1 and o is not None:
                    C = int(W.shape[0]); o = [x for x in o if 0 <= x < C]
                s2 = {}
                if o is not None: s2["out_idx"] = o
                if i is not None: s2["in_idx"] = i
                if s2: safe[kkey] = s2
            logger.info(f"[INDEX_MAP-VIT][exit={exit_i}] mapped {len(safe)} params (blocks={n_blocks} dim={dim})")
            return safe
        except Exception as e:
            logger.warning(f"[INDEX_MAP-VIT][exit={exit_i}] failed ({e}); no-SNIP fallback")
            return {}

    def _build_index_map_for_exit(self, exit_i: int) -> Dict[str, Dict[str, List[int]]]:
        if self._arch_is_recurrent():
            return self._build_index_map_for_exit_gru(exit_i)
        if self._arch_is_vit():
            return self._build_index_map_for_exit_vit(exit_i)
        mask = self._get_mask_for_exit(exit_i)
        if not mask:
            return {}

        arch_fn  = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        blk_to   = self.blks_to_exit[exit_i]
        net_args["depth"]        = blk_to + 1
        net_args["blks_to_exit"] = self.blks_to_exit[: exit_i + 1]
        net_args["no_of_exits"]  = exit_i + 1
        net_args["width_scale"]  = 1.0

        net = arch_fn(device="cpu", **net_args)
        sd  = net.state_dict()
        nmods = dict(net.named_modules())

        def _keep_for(layer_base: str, dim0: int) -> List[int]:
            sel = mask.get(layer_base)
            if sel is None:
                return list(range(dim0))
            out = [int(i) for i in sel if 0 <= int(i) < dim0]
            return out if out else list(range(dim0))

        def _pair_conv_for_tensor_key(k: str) -> str:
            base = k.rsplit(".", 1)[0]
            if base == "bn1":
                return "conv1"
            if ".bn1" in base:
                return base.replace(".bn1", ".conv1")
            if ".bn2" in base:
                return base.replace(".bn2", ".conv2")
            if ".downsample.1" in base:
                return base.replace(".downsample.1", ".downsample.0")

            eh_match = _re.match(r'(exit_heads\.\d+\.features\.)(\d+)', base)
            if eh_match:
                prefix = eh_match.group(1)
                bn_idx = int(eh_match.group(2))
                if bn_idx > 0:
                    return f"{prefix}{bn_idx - 1}"

            return base

        stem_out_idx = _keep_for("conv1", net.conv1.out_channels)
        stage_width_idx = stem_out_idx

        logger.info(f"[INDEX_MAP][exit={exit_i}] STEM: out_idx={stem_out_idx[:8]}... ({len(stem_out_idx)} ch)")

        layer_indices: Dict[str, Dict[str, List[int]]] = {}

        exit_block_width: Dict[int, List[int]] = {}

        layer_indices["conv1"] = {
            "out_idx": stem_out_idx,
            "in_idx": list(range(net.conv1.in_channels))
        }

        blk_global = 0
        for s_idx, stage in enumerate(net.layers):
            for b_idx, block in enumerate(stage):
                c1_name = f"layers.{s_idx}.{b_idx}.conv1"
                c2_name = f"layers.{s_idx}.{b_idx}.conv2"
                ds_name = f"layers.{s_idx}.{b_idx}.downsample.0"

                c1_out_idx = _keep_for(c1_name, block.conv1.out_channels)
                layer_indices[c1_name] = {
                    "out_idx": c1_out_idx,
                    "in_idx": list(stage_width_idx)
                }

                c2_out_raw = _keep_for(c2_name, block.conv2.out_channels)

                if block.downsample is None:
                    c2_out_idx = list(stage_width_idx)
                    if s_idx == 0 and b_idx < 2:
                        logger.info(f"[IDENTITY] exit={exit_i} {c2_name}: raw={c2_out_raw[:5]}...(len={len(c2_out_raw)}), "
                                   f"stage_width={c2_out_idx[:5]}...(len={len(c2_out_idx)}) (MUST MATCH)")
                else:
                    ds_out_idx = _keep_for(ds_name, block.downsample[0].out_channels)
                    c2_out_idx = ds_out_idx
                    layer_indices[ds_name] = {
                        "out_idx": ds_out_idx,
                        "in_idx": list(stage_width_idx)
                    }
                    logger.info(f"[PROJ] exit={exit_i} {c2_name}: old_stage={stage_width_idx[:5]}...(len={len(stage_width_idx)}), "
                               f"ds_out={ds_out_idx[:5]}...(len={len(ds_out_idx)})")
                    stage_width_idx = ds_out_idx

                layer_indices[c2_name] = {
                    "out_idx": c2_out_idx,
                    "in_idx": c1_out_idx
                }

                exit_block_width[blk_global] = list(stage_width_idx)
                blk_global += 1

        total_blocks = blk_global
        blks = getattr(net, 'blks_to_exit', [])

        idxmap: Dict[str, Dict[str, List[int]]] = {}

        for head_i, blk_idx in enumerate(blks):
            blk_idx = int(blk_idx)

            if blk_idx < 0:
                resolved = total_blocks + blk_idx
                logger.info(f"[EXIT_HEAD] Resolved blks_to_exit[{head_i}]={blk_idx} "
                            f"-> blk_idx={resolved} (total_blocks={total_blocks})")
                blk_idx = resolved

            if blk_idx not in exit_block_width:
                logger.warning(f"[EXIT_HEAD] blk_idx={blk_idx} not in exit_block_width "
                               f"(keys={sorted(exit_block_width.keys())}), skipping head {head_i}")
                continue

            snip_in_idx = exit_block_width[blk_idx]
            first_conv_key = f"exit_heads.{head_i}.features.0.weight"
            logger.info(f"[EXIT_HEAD] exit={exit_i} head={head_i}: blk_idx={blk_idx}, "
                       f"snip_in_idx len={len(snip_in_idx)}, first 5={snip_in_idx[:5]}")
            if first_conv_key in sd and sd[first_conv_key].ndim == 4:
                tw_head = len(snip_in_idx)
                full_head_out = int(sd[first_conv_key].shape[0])
                head_out_idx = list(range(min(tw_head, full_head_out)))
                idxmap[first_conv_key] = {"out_idx": head_out_idx, "in_idx": snip_in_idx}

                first_bn_weight_key = f"exit_heads.{head_i}.features.1.weight"
                if first_bn_weight_key in sd and sd[first_bn_weight_key].ndim == 1:
                    idxmap[first_bn_weight_key] = {"out_idx": head_out_idx}

                if exit_i == 0:
                    logger.info(f"[EXIT_HEAD] {first_conv_key}: in_idx={snip_in_idx[:5]}... ({len(snip_in_idx)} ch), "
                                f"out_idx prefix len={len(head_out_idx)} (SNIP/SCALE parity narrow head)")

        for k, arr in sd.items():
            if k in idxmap:
                continue

            if k.startswith("exit_heads.") and ".features.0." not in k:
                continue

            if k.endswith(".weight"):
                base = k[:-7]
                if base in layer_indices:
                    spec = layer_indices[base]
                    if arr.ndim == 4:
                        idxmap[k] = {"out_idx": spec["out_idx"], "in_idx": spec["in_idx"]}
                    elif arr.ndim == 2:
                        idxmap[k] = {"in_idx": spec.get("in_idx", list(range(arr.shape[1])))}
                elif (k.endswith(".fc.weight") or k.endswith("linear.weight")) and arr.ndim == 2:
                    if not k.startswith("exit_heads."):
                        idxmap[k] = {"in_idx": list(stage_width_idx)}
                elif arr.ndim == 1:
                    convb = _pair_conv_for_tensor_key(k)
                    if convb in layer_indices:
                        out_idx = layer_indices[convb]["out_idx"]
                        idxmap[k] = {"out_idx": out_idx}

            elif arr.ndim == 1:
                if k.endswith(".fc.bias") or k.endswith("linear.bias"):
                    continue
                C = int(arr.shape[0])
                convb = _pair_conv_for_tensor_key(k)
                if convb in layer_indices:
                    out_idx = layer_indices[convb]["out_idx"]
                    idxmap[k] = {"out_idx": out_idx}

        safe: Dict[str, Dict[str, List[int]]] = {}
        for k, spec in idxmap.items():
            W = sd[k]
            o = spec.get("out_idx")
            i = spec.get("in_idx")
            if W.ndim in (4, 2):
                OC, IC = int(W.shape[0]), int(W.shape[1])
                if o is not None:
                    o = [x for x in o if 0 <= x < OC]
                if i is not None:
                    i = [x for x in i if 0 <= x < IC]
            elif W.ndim == 1 and o is not None:
                C = int(W.shape[0])
                o = [x for x in o if 0 <= x < C]
            spec2 = {}
            if o is not None:
                spec2["out_idx"] = o
            if i is not None:
                spec2["in_idx"] = i
            if spec2:
                safe[k] = spec2

        return safe

    def _param_idxs_from_idxmap(self, exit_i: int, idxmap: Dict[str, Dict[str, List[int]]]) -> Dict[str, List[torch.Tensor]]:
        trainable_keys = [k for k in self.exit_local_sd_keys[exit_i] if k in self.global_sd_keys]
        full_keys = self.exit_full_sd_keys.get(exit_i, [])
        bn_keys = [k for k in full_keys if k not in trainable_keys and
                   (k.endswith('running_mean') or k.endswith('running_var'))]
        keys = trainable_keys + bn_keys

        prefix_idxs = self._prefix_param_idxs.get(exit_i, {})

        out: Dict[str, List[torch.Tensor]] = {}
        for k in keys:
            if k not in self._full_shapes:
                continue
            shp = self._full_shapes[k]
            pfx = prefix_idxs.get(k)

            if len(shp) == 4:
                O, I, KH, KW = shp
                pfx_out = pfx[0] if pfx and len(pfx) >= 1 else torch.arange(O)
                pfx_in  = pfx[1] if pfx and len(pfx) >= 2 else torch.arange(I)
                snip_spec = idxmap.get(k, {})
                out_idx = torch.as_tensor(snip_spec["out_idx"], dtype=torch.long) if "out_idx" in snip_spec else pfx_out.clone()
                in_idx  = torch.as_tensor(snip_spec["in_idx"],  dtype=torch.long) if "in_idx"  in snip_spec else pfx_in.clone()
                out[k] = [out_idx, in_idx, torch.arange(KH), torch.arange(KW)]
            elif len(shp) == 2:
                O, I = shp
                pfx_out = pfx[0] if pfx and len(pfx) >= 1 else torch.arange(O)
                pfx_in  = pfx[1] if pfx and len(pfx) >= 2 else torch.arange(I)
                snip_spec = idxmap.get(k, {})
                out_idx = torch.as_tensor(snip_spec["out_idx"], dtype=torch.long) if "out_idx" in snip_spec else pfx_out.clone()
                in_idx  = torch.as_tensor(snip_spec["in_idx"],  dtype=torch.long) if "in_idx"  in snip_spec else pfx_in.clone()
                out[k] = [out_idx, in_idx]
            elif len(shp) == 1:
                C = shp[0]
                if k.endswith(".fc.bias") or k.endswith("linear.bias"):
                    out[k] = [torch.arange(C)]
                else:
                    pfx_c = pfx[0] if pfx and len(pfx) >= 1 else torch.arange(C)
                    snip_spec = idxmap.get(k, {})
                    out_idx = torch.as_tensor(snip_spec["out_idx"], dtype=torch.long) if "out_idx" in snip_spec else pfx_c.clone()
                    out[k] = [out_idx]
            else:
                out[k] = [torch.arange(s) for s in shp]
        return out

    def _extract_snip_dense(self, exit_i: int, src_map: dict, keys: list) -> list:
        idxmap = self._exit_index_map.get(exit_i, {})
        narrow_shapes = getattr(self, "_narrow_shapes_by_exit", {}).get(exit_i, {})
        result = []
        for k in keys:
            arr = src_map.get(k)
            if arr is None:
                result.append(np.zeros(1, dtype=np.float32))
                continue
            spec = idxmap.get(k)
            if spec is None:
                a = np.asarray(arr)
                tgt = narrow_shapes.get(k)
                if tgt is not None and tuple(a.shape) != tuple(tgt):
                    _is_head_key = k.startswith("exit_heads.") or k.endswith(".fc.weight") or k.endswith(".fc.bias")
                    if not _is_head_key:
                        raise RuntimeError(
                            f"[SNIP][S2b] _extract_snip_dense exit={exit_i}: TRUNK key '{k}' has NO "
                            f"index-map spec but shape {tuple(a.shape)} != narrow {tuple(tgt)} -> "
                            f"refusing to prefix-slice (would send WRONG channels for a scattered "
                            f"mask). The per-exit index map is missing/stale (build failed upstream).")
                    sl = tuple(slice(0, min(int(s), int(t))) for s, t in zip(a.shape, tgt))
                    a = a[sl]
                result.append(a)
                continue
            t = torch.from_numpy(np.asarray(arr))
            out_idx = spec.get("out_idx")
            in_idx = spec.get("in_idx")
            if t.ndim == 4:
                if out_idx is not None:
                    t = t[torch.tensor(out_idx, dtype=torch.long)]
                if in_idx is not None:
                    t = t[:, torch.tensor(in_idx, dtype=torch.long)]
            elif t.ndim == 1 and out_idx is not None:
                t = t[torch.tensor(out_idx, dtype=torch.long)]
            elif t.ndim == 2:
                if out_idx is not None:
                    t = t[torch.tensor(out_idx, dtype=torch.long)]
                if in_idx is not None:
                    t = t[:, torch.tensor(in_idx, dtype=torch.long)]
            result.append(t.numpy())
        return result

    def _prepare_exit_indices_for_round(self, exit_i: int) -> None:
        keep_ratio = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
        use_snip = (
            getattr(self, "_snip_any", False)
            and exit_i < len(self.pruning_mode)
            and str(self.pruning_mode[exit_i]).lower() == "snip"
            and keep_ratio < 0.999
        )
        if not use_snip:
            return

        mask_obj = self._snip_mask_cache.get(exit_i)
        if mask_obj is None or not mask_obj:
            current_mask_id = None
        else:
            current_mask_id = id(mask_obj)
        cached_mask_id = self._index_map_mask_id.get(exit_i)

        mask_len = len(mask_obj) if mask_obj else 0
        conv1_ch = len(mask_obj.get('conv1', [])) if mask_obj and 'conv1' in mask_obj else -1
        logger.info(f"[SNIP]_prepare_exit_indices exit={exit_i}: keep_ratio={keep_ratio:.3f}, "
                   f"mask_len={mask_len}, conv1_channels={conv1_ch}, "
                   f"mask_id={current_mask_id}, cached_id={cached_mask_id}")

        needs_rebuild = (
            exit_i not in self._exit_index_map
            or cached_mask_id != current_mask_id
            or current_mask_id is None
        )

        if needs_rebuild:
            rebuild_reason = "stale" if cached_mask_id is not None else "cold"
            idxmap = self._build_index_map_for_exit(exit_i)
            if not idxmap:
                return
            self._exit_index_map[exit_i] = idxmap
            self._index_map_mask_id[exit_i] = current_mask_id

            fc_keys = [k for k in idxmap if 'fc' in k.lower() or 'linear' in k.lower()]
            eh_keys = [k for k in idxmap if k.startswith('exit_heads.')]
            eh_first_conv = [k for k in eh_keys if '.features.0.' in k]
            logger.info(f"[SNIP]Built index map for exit {exit_i}: {len(idxmap)} keys "
                        f"(fc_keys={len(fc_keys)}, exit_head_keys={len(eh_keys)}, "
                        f"eh_first_conv={len(eh_first_conv)}, rebuild={rebuild_reason})")
            for k in eh_first_conv:
                spec = idxmap.get(k, {})
                in_idx = spec.get("in_idx", [])
                out_idx = spec.get("out_idx", [])
                logger.info(f"[SNIP]  {k}: in_idx={len(in_idx) if in_idx else 'None'} "
                           f"out_idx={len(out_idx) if out_idx else 'None'}")

            snip_cache_key = (int(exit_i), "snip")
            if snip_cache_key in self._mask_cache:
                del self._mask_cache[snip_cache_key]

        self.param_idxs[exit_i] = self._param_idxs_from_idxmap(exit_i, self._exit_index_map[exit_i])

    def _masks_for(self, lid: int, width_scale: float):
        s = float(width_scale)

        keep_ratio = float(self.width_scaling[lid]) if lid < len(self.width_scaling) else 1.0
        would_use_snip = (
            getattr(self, "_snip_any", False)
            and lid < len(self.pruning_mode)
            and str(self.pruning_mode[lid]).lower() == "snip"
            and lid in getattr(self, "_exit_index_map", {})
            and keep_ratio < 0.999
        )

        cache_key = (int(lid), round(s, 6))
        if cache_key in self._mask_cache:
            return self._mask_cache[cache_key]

        try:
            if abs(s - float(self.width_scaling[lid])) < 1e-8:
                masks = self._level_idx[lid]
                self._mask_cache[cache_key] = masks
                return masks
        except Exception:
            pass

        masks = {}
        for k in self._all_full_keys:
            shp = self._full_shapes[k]
            try:
                masks[k] = _keywise_mask(k, shp, s)
            except Exception:
                masks[k] = torch.ones(shp, dtype=torch.bool)

        self._mask_cache[cache_key] = masks
        return masks

    def _maybe_force_off_vit_snip(self):
        if not getattr(self, "_snip_any", False) or getattr(self, "_vit_snip_forced_off", False):
            return
        import os as _os_vs
        if _os_vs.environ.get("SNOWFL_VIT_SNIP", "0") == "1":
            try:
                _is_vit = self._arch_is_vit()
            except Exception:
                _is_vit = False
            if _is_vit:
                print("[ViT][SNIP-ON] SNOWFL_VIT_SNIP=1 -> SNIP ACTIVE on ViT: embed_dim FULL, "
                      "per-tier lever = SNIP-pruned internal attn-head/mlp widths "
                      "(the ResNet-channel-SNIP analog for DeiT). width_scaling = internal-keep.")
            self._vit_snip_forced_off = True
            return
        try:
            _is_vit = self._arch_is_vit()
        except Exception:
            _is_vit = False
        if _is_vit:
            print("[ViT][SNIP-OFF] pruning_mode requested SNIP, but the ViT tier lever "
                  "is structured WIDTH-SLICING on embed_dim (SNIP aggregation unsupported "
                  "on ViT: embed_dim residual-stream vs internal-width collision). "
                  "Forcing SNIP OFF for ViT -> width-slicing only. "
                  "(Set SNOWFL_VIT_SNIP=1 to enable genuine internal-width SNIP.)")
            self._snip_any = False
            self.pruning_mode = ["none"] * len(self.pruning_mode)
        self._vit_snip_forced_off = True

    _RESUME_ATTRS = ("clients_exit", "_ema_cover_rounds", "_snip_masks_by_exit", "_snip_mask_cache")

    def _resume_state(self) -> dict:
        return _resume_snapshot(self, self._RESUME_ATTRS)

    def _restore_state(self, state: dict) -> None:
        for a, v in state.items():
            setattr(self, a, v)

    def _save_checkpoint(self, rnd: int, params) -> None:
        save_strategy_checkpoint(self, rnd, params, self._resume_state())

    def _maybe_load_checkpoint(self) -> Optional[int]:
        got = load_strategy_checkpoint(self)
        if got is None:
            return None
        rnd, params, state = got
        self._last_global_params = params
        self._restore_state(state)
        logger.info(f"[CHUNK-RESUME] {type(self).__name__}: global weights and {sorted(state)} restored from round {rnd}")
        return rnd

    def configure_fit(self, rnd, parameters: Parameters, client_manager):
        self._maybe_force_off_vit_snip()
        if self._central_snip_enabled and self._snip_any:
            need_cold = not getattr(self, "_snip_mask_cache", None)
            need_refresh = (getattr(self, "_snip_mask_cache", None) is not None
                            and self._snip_refresh_every > 0
                            and rnd % self._snip_refresh_every == 0)
            if need_cold or need_refresh:
                msg = "cold start" if need_cold else f"periodic refresh @ round {rnd}"
                print(f"[SERVER][SNIP] Computing per-exit masks on central VAL ({msg})...")
                if need_refresh:
                    self._global_snip_scores = None
                self._snip_roll_round = int(rnd)
                self._snip_masks_by_exit = self._compute_central_masks_for_exits()
                self._snip_mask_cache = copy.deepcopy(self._snip_masks_by_exit)
                self._log_mask_hash(f"rescore/refresh r{rnd}")
                self._log_snip_mask_nesting(tag=f"[refresh r{getattr(self,'_round_idx','?')}]")

                if need_refresh:
                    self._exit_index_map = {}
                    self._index_map_mask_id = {}
                    logger.info(f"[SNIP]Cleared stale index maps after SNIP refresh at round {rnd}")

                for exit_i in range(self.no_of_exits):
                    width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
                    if width_scale < 0.999:
                        self._prepare_exit_indices_for_round(exit_i)

        base = super().configure_fit(rnd, self._last_global_params, client_manager)
        if not base:
            return base

        self._round_index_map = {}
        patched = []

        _snip_full_sd = None

        def _client_lid(cid: str) -> int:
            try:
                app_mode = getattr(self.ckp.config.app.args, "mode", "multi_tier")
            except Exception:
                app_mode = "multi_tier"
            if str(app_mode).lower() == "maximum":
                return max(0, self.no_of_exits - 1)
            return int(cid) % max(1, self.no_of_exits)

        if not hasattr(self, "clients_exit") or not isinstance(self.clients_exit, dict):
            self.clients_exit = {}

        for client, fitins in base:
            exit_i = self.clients_exit.get(client.cid, _client_lid(client.cid))

            c = dict(fitins.config or {})
            c.update({
                "keyset_kind": "full",
                "send_full_local_state": True,
            })

            snip = self._get_mask_for_exit(exit_i)
            if snip:
                c["snip_mask"] = snip
                c["need_bn_recal"] = True
                c["bn_calib_source"] = "val"
                c["bn_calib_batches"] = 200

            fitins.config = c

            local_keys    = self.exit_full_sd_keys[exit_i]

            _is_snip_exit = (
                getattr(self, "_snip_any", False)
                and exit_i < len(self.pruning_mode)
                and str(self.pruning_mode[exit_i]).lower() == "snip"
                and float(self.width_scaling[exit_i] if exit_i < len(self.width_scaling) else 1.0) < 0.999
            )

            if _is_snip_exit and not (getattr(self, "_exit_index_map", {}) or {}).get(exit_i):
                raise RuntimeError(
                    f"[SNIP][S2] configure_fit: snip exit {exit_i} (mode=snip, width<1) has an EMPTY "
                    f"_exit_index_map -> _extract_snip_dense would prefix-slice scattered trunk convs "
                    f"to WRONG channels. Index-map build failed upstream; refusing to send corrupt weights.")

            if _is_snip_exit:
                if _snip_full_sd is None:
                    _full_arrs = parameters_to_weights(self._last_global_params)
                    _snip_full_sd = dict(zip(self._all_full_keys, _full_arrs))
                local_weights = self._extract_snip_dense(exit_i, _snip_full_sd, local_keys)
                c["snip_dense"] = "1"
                _nshapes = getattr(self, "_narrow_shapes_by_exit", {}).get(exit_i, {})
                _hpref = f"exit_heads.{exit_i}."
                _head_total = sum(1 for k in local_keys if k.startswith(_hpref))
                _head_ok = sum(
                    1 for k, w in zip(local_keys, local_weights)
                    if k.startswith(_hpref) and k in _nshapes
                    and tuple(np.asarray(w).shape) == tuple(_nshapes[k])
                )
                logger.info(f"[SNIP-HEAD][configure_fit] rnd={rnd} exit={exit_i} cid={client.cid}: "
                            f"head_keys_shape_ok={_head_ok}/{_head_total} "
                            f"(must be {_head_total}/{_head_total}; if < that, head/FC will train from RANDOM init -> collapse)")
                if rnd <= 3:
                    _sample_shapes = [(k, list(np.asarray(w).shape))
                                      for k, w in zip(local_keys[:3], local_weights[:3])]
                    logger.info(f"[configure_fit] exit={exit_i}: Sending {len(local_weights)} "
                                f"EXTRACTED dense weights (cid={client.cid}), samples={_sample_shapes}")
            else:
                local_weights = self._get_full_exit_weights(exit_i, self._last_global_params)

            fitins.parameters = weights_to_parameters(local_weights)
            fitins.config = dict(fitins.config or {}, keys_prog=local_keys, lid_hint=exit_i)

            patched.append((client, fitins))

        return patched

    def _score_keyset(self, keys: List[str], local_list: List[NDArray]) -> Tuple[int, int, int]:
        len_match = int(len(keys) == len(local_list))
        exact = 0
        rank = 0
        L = min(len(keys), len(local_list), 24)
        for i in range(L):
            exp = self._full_shapes[keys[i]]
            got = np.asarray(local_list[i]).shape
            if got == exp:
                exact += 1
            elif len(got) == len(exp):
                rank += 1
        return (len_match, exact, rank)

    def _choose_keyset(
        self,
        n: int,
        lid_default: int,
        local_list: List[NDArray],
        key_sig: Optional[str],
        key_kind: Optional[str],
    ) -> Tuple[int, List[str], str]:
        ef = self.exit_full_sd_keys.get(lid_default, [])
        et = self.exit_local_sd_keys.get(lid_default, [])
        if len(ef) == n:
            return lid_default, ef, "hinted:exit_full(len ok)"
        if len(et) == n:
            return lid_default, et, "hinted:exit_train(len ok)"

        if key_kind in ("full", "train"):
            src = self.exit_full_sd_keys if key_kind == "full" else self.exit_local_sd_keys
            ks = src.get(lid_default)
            if ks is not None and len(ks) == n:
                return lid_default, ks, f"kind:{key_kind}@lid (len ok)"
            for lvl, ks in src.items():
                if len(ks) == n:
                    return lvl, ks, f"kind:{key_kind} (len match)"

        def _score(keys: List[str]) -> Tuple[int, int, int]:
            len_match = int(len(keys) == n)
            exact = 0
            rank = 0
            L = min(len(keys), n, 24)
            for i in range(L):
                exp = self._full_shapes[keys[i]]
                got = np.asarray(local_list[i]).shape
                if got == exp:
                    exact += 1
                elif len(got) == len(exp):
                    rank += 1
            return (len_match, exact, rank)

        candidates: List[Tuple[int, str, List[str], Tuple[int, int, int]]] = []
        for lvl, ks in self.exit_full_sd_keys.items():
            if len(ks) == n:
                candidates.append((lvl, "exit_full", ks, _score(ks)))
        for lvl, ks in self.exit_local_sd_keys.items():
            if len(ks) == n:
                candidates.append((lvl, "exit_train", ks, _score(ks)))
        if candidates:
            best = max(candidates, key=lambda t: (t[3], -int(t[0] == lid_default)))
            lvl, kind, ks, sc = best
            return lvl, ks, f"{kind} (best len+shape score={sc})"

        if key_sig and key_sig in self._sig2keys:
            lid_s, kind_s, keys_s = self._sig2keys[key_sig]
            if len(keys_s) == n:
                lid_final = lid_s if lid_s >= 0 else lid_default
                return lid_final, keys_s, f"sig:{kind_s} (len ok)"

        fallback: List[Tuple[int, str, List[str], Tuple[int, int, int]]] = []
        fallback.append((lid_default, "global_train", self.global_sd_keys, _score(self.global_sd_keys)))
        fallback.append((lid_default, "full_all", self._all_full_keys, _score(self._all_full_keys)))
        lvl, kind, ks, sc = max(fallback, key=lambda t: t[3])
        import sys as _sys
        _sys.stderr.write(
            f"\n!!! [KEYSET-FALLBACK] n={n} lid_default={lid_default} key_sig={key_sig} "
            f"key_kind={key_kind} -> {kind} lvl={lvl} len(ks)={len(ks)} score={sc} "
            f"(exit_local_lens={{ {','.join(f'{l}:{len(v)}' for l,v in self.exit_local_sd_keys.items())} }})\n")
        _sys.stderr.flush()
        if len(ks) != n:
            _known = sorted({len(v) for v in self.exit_full_sd_keys.values()} |
                            {len(v) for v in self.exit_local_sd_keys.values()})
            raise RuntimeError(
                f"[KEYSET][DESYNC] client returned n={n} tensors, matching NO registered keyset "
                f"(known per-exit lengths={_known}); best fallback '{kind}' has {len(ks)} keys "
                f"(lid_default={lid_default}, key_sig={key_sig}). Refusing to aggregate a payload "
                f"we cannot align -- zipping these would mispair tensors into the global model. "
                f"A client's live geometry disagrees with the server's exit keyset (e.g. a mis-built "
                f"regroup rebuild -- see the exit_heads head-count guard in the client).")
        return lvl, ks, f"{kind} (fallback, score={sc})"

    def _snip_scatter_add(
        self,
        acc: Dict[str, NDArray],
        acc2: Dict[str, NDArray],
        cnt: Dict[str, NDArray],
        cnt_raw: Dict[str, NDArray],
        full_sd: Dict[str, NDArray],
        k: str,
        c_arr: NDArray,
        w_i: float,
        spec: Dict[str, List[int]],
    ) -> bool:
        g_arr = full_sd[k]
        out_idx = spec.get("out_idx")
        in_idx = spec.get("in_idx")

        if g_arr.ndim == 4:
            oi = np.array(out_idx, dtype=np.intp) if out_idx else np.arange(g_arr.shape[0])
            ii = np.array(in_idx, dtype=np.intp) if in_idx else np.arange(g_arr.shape[1])
            if c_arr.shape == (len(oi), len(ii), g_arr.shape[2], g_arr.shape[3]):
                ix = np.ix_(oi, ii, np.arange(g_arr.shape[2]), np.arange(g_arr.shape[3]))
                if np.all(np.isfinite(c_arr)):
                    _c32 = c_arr.astype(np.float32)
                    acc[k][ix] += w_i * _c32
                    acc2[k][ix] += w_i * (_c32 ** 2)
                    cnt[k][ix] += w_i
                    cnt_raw[k][ix] += 1.0
                    if k in ("conv1", "layers.0.0.conv1", "layers.1.0.conv1", "layers.2.0.conv1") \
                            and getattr(self, "_round_idx", 0) <= 1:
                        _oi_sorted = np.sort(oi)
                        _is_prefix = bool(np.array_equal(_oi_sorted, np.arange(len(oi))))
                        logger.info(
                            f"[SCATTER-APPLY] {k}: kept_out={len(oi)}/{g_arr.shape[0]} "
                            f"out_idx_range=[{int(_oi_sorted[0])}..{int(_oi_sorted[-1])}] "
                            f"is_prefix={_is_prefix} kept_in={len(ii)}/{g_arr.shape[1]}")
                    return True
            return False

        if g_arr.ndim == 2:
            oi = np.array(out_idx, dtype=np.intp) if out_idx else np.arange(g_arr.shape[0])
            ii = np.array(in_idx, dtype=np.intp) if in_idx else np.arange(g_arr.shape[1])
            if c_arr.shape == (len(oi), len(ii)):
                if np.all(np.isfinite(c_arr)):
                    _ix2 = np.ix_(oi, ii)
                    _c32 = c_arr.astype(np.float32)
                    acc[k][_ix2] += w_i * _c32
                    acc2[k][_ix2] += w_i * (_c32 ** 2)
                    cnt[k][_ix2] += w_i
                    cnt_raw[k][_ix2] += 1.0
                    return True
            return False

        if g_arr.ndim == 1 and out_idx is not None:
            oi = np.array(out_idx, dtype=np.intp)
            if c_arr.shape[0] == len(oi):
                if np.all(np.isfinite(c_arr)):
                    _c32 = c_arr.astype(np.float32)
                    acc[k][oi] += w_i * _c32
                    acc2[k][oi] += w_i * (_c32 ** 2)
                    cnt[k][oi] += w_i
                    cnt_raw[k][oi] += 1.0
                    return True
            return False

        return False

    def _gru_gate_scatter_add(
        self,
        acc: Dict[str, NDArray],
        acc2: Dict[str, NDArray],
        cnt: Dict[str, NDArray],
        cnt_raw: Dict[str, NDArray],
        full_sd: Dict[str, NDArray],
        k: str,
        c_arr: NDArray,
        w_i: float,
    ) -> bool:
        g_arr = full_sd[k]
        is_w = _is_gru_2d_weight(k)
        is_b = _is_gru_bias(k)
        if not (is_w or is_b):
            return False

        O = int(g_arr.shape[0])
        Oc = int(c_arr.shape[0])
        if O % 3 != 0 or Oc % 3 != 0:
            return False
        if Oc >= O:
            return False
        H = O // 3
        Hp = Oc // 3

        if is_b:
            if c_arr.ndim != 1:
                return False
            if not np.all(np.isfinite(c_arr)):
                return False
            rows = np.concatenate([
                np.arange(0, Hp), np.arange(H, H + Hp), np.arange(2 * H, 2 * H + Hp)
            ]).astype(np.intp)
            cw = c_arr.astype(np.float32)
            acc[k][rows] += w_i * cw
            acc2[k][rows] += w_i * (cw ** 2)
            cnt[k][rows] += w_i
            cnt_raw[k][rows] += 1.0
            return True

        if g_arr.ndim != 2 or c_arr.ndim != 2:
            return False
        Ig = int(g_arr.shape[1])
        Ic = int(c_arr.shape[1])
        n_cols = min(Ic, Ig)
        if not np.all(np.isfinite(c_arr[:, :n_cols])):
            return False
        col_idx = np.arange(0, n_cols).astype(np.intp)
        cw = c_arr[:, :n_cols].astype(np.float32)
        for g in range(3):
            g_rows = np.arange(g * H, g * H + Hp).astype(np.intp)
            c_rows = slice(g * Hp, g * Hp + Hp)
            ix = np.ix_(g_rows, col_idx)
            _cwg = cw[c_rows, :]
            acc[k][ix] += w_i * _cwg
            acc2[k][ix] += w_i * (_cwg ** 2)
            cnt[k][ix] += w_i
            cnt_raw[k][ix] += 1.0
        return True

    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
        current_parameters: Parameters,
        server=None,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        full_params = self._ensure_full_global()
        full_list = parameters_to_weights(full_params)
        full_sd = {k: np.asarray(v) for k, v in zip(self._all_full_keys, full_list)}

        acc = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}
        acc2 = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}
        cnt = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}
        cnt_raw = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}

        used_keys = 0
        snip_scatter_ok = 0
        snip_scatter_fallback = 0
        snip_prefix_silent = 0
        _silent_keys = set()

        results = sorted(results, key=lambda cr: str(getattr(cr[0], 'cid', '')).rjust(12, '0'))
        for client, fit_res in results:
            local_list = parameters_to_weights(fit_res.parameters)
            n = len(local_list)
            metrics = fit_res.metrics or {}

            lid_default = (getattr(self, '_current_round_train_lids', {}) or {}).get(
                client.cid, self.clients_exit.get(client.cid, 0))
            lid, local_keys, match_reason = self._choose_keyset(
                n, lid_default, local_list, metrics.get("key_sig"), metrics.get("keyset_kind")
            )

            w_i = float(getattr(fit_res, "num_examples", 1.0))

            _is_snip = (
                getattr(self, "_snip_any", False)
                and lid < len(self.pruning_mode)
                and str(self.pruning_mode[lid]).lower() == "snip"
                and lid in self._exit_index_map
                and float(self.width_scaling[lid] if lid < len(self.width_scaling) else 1.0) < 0.999
            )
            snip_idxmap = self._exit_index_map.get(lid, {}) if _is_snip else {}

            for k, arr in zip(local_keys, local_list):
                if k not in full_sd:
                    continue

                g_arr = full_sd[k]
                c_arr = np.asarray(arr)

                if not np.issubdtype(g_arr.dtype, np.floating):
                    continue

                if g_arr.ndim != c_arr.ndim:
                    continue

                if _is_snip and k in snip_idxmap:
                    ok = self._snip_scatter_add(acc, acc2, cnt, cnt_raw, full_sd, k, c_arr, w_i, snip_idxmap[k])
                    if ok:
                        snip_scatter_ok += 1
                        used_keys += 1
                        continue
                    else:
                        snip_scatter_fallback += 1
                        try:
                            _finite = bool(np.all(np.isfinite(np.asarray(c_arr))))
                        except Exception:
                            _finite = True
                        if not _finite:
                            continue
                        try:
                            _mm_i = list(local_keys).index(k) if k in local_keys else -1
                            _first_mm = None
                            for _ii,(_kk,_aa) in enumerate(zip(local_keys, local_list)):
                                _exp = self._full_shapes.get(_kk)
                                if _exp is not None and tuple(np.asarray(_aa).shape) != tuple(_exp):
                                    _first_mm = (_ii, _kk, tuple(np.asarray(_aa).shape), tuple(_exp)); break
                            import sys as _sys
                            _sys.stderr.write(
                                f"\n!!! [D1-CAPTURE] cid={getattr(client,'cid','?')} lid={lid} "
                                f"lid_default={lid_default} match_reason={match_reason!r} "
                                f"n={n} len(local_keys)={len(local_keys)} key={k!r} idx_of_key={_mm_i} "
                                f"client_shape={tuple(c_arr.shape)} first_mismatch={_first_mm}\n")
                            _sys.stderr.flush()
                        except Exception as _dbg_e:
                            import sys as _sys; _sys.stderr.write(f"[D1-CAPTURE-ERR] {_dbg_e}\n")
                        raise RuntimeError(
                            f"[SNIP][D1] aggregate scatter: key '{k}' IS in the index map but "
                            f"_snip_scatter_add failed (client shape {tuple(c_arr.shape)} vs index "
                            f"out/in spec) -> refusing to prefix-sum WRONG channels into the global.")

                if (_is_gru_2d_weight(k) or _is_gru_bias(k)) and c_arr.shape[0] < g_arr.shape[0]:
                    if self._gru_gate_scatter_add(acc, acc2, cnt, cnt_raw, full_sd, k, c_arr, w_i):
                        used_keys += 1
                        continue

                min_shape = tuple(min(gs, cs) for gs, cs in zip(g_arr.shape, c_arr.shape))
                if any(m == 0 for m in min_shape):
                    continue
                region = tuple(slice(0, m) for m in min_shape)

                c_region = c_arr[region]
                if not np.all(np.isfinite(c_region)):
                    continue

                _cr32 = c_region.astype(np.float32)
                acc[k][region] += w_i * _cr32
                acc2[k][region] += w_i * (_cr32 ** 2)
                cnt[k][region] += w_i
                cnt_raw[k][region] += 1.0
                used_keys += 1
                if _is_snip and c_arr.ndim >= 1 and c_arr.shape[0] < g_arr.shape[0]:
                    snip_prefix_silent += 1
                    if len(_silent_keys) < 20:
                        _silent_keys.add(f"{k}|{tuple(c_arr.shape)}->{tuple(g_arr.shape)}|inmap={k in snip_idxmap}")

        if snip_scatter_ok > 0 or snip_scatter_fallback > 0 or snip_prefix_silent > 0:
            logger.info(f"[aggregate_fit] rnd={rnd}: SNIP scatter ok={snip_scatter_ok}, "
                        f"fallback={snip_scatter_fallback}, PREFIX_SILENT={snip_prefix_silent}, total_used={used_keys}")
            if snip_prefix_silent > 0 and rnd <= 2:
                logger.info(f"[SILENT_KEYS] {sorted(_silent_keys)}")

        _gb_diag = (__import__("os").environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0")
        _scatter_probe_keys = ["conv1"] + [
            f"layers.{s}.0.conv1" for s in range(3)
        ] + [f"layers.{s}.0.conv2" for s in range(3)]
        if (_gb_diag or rnd <= 3):
            for _pk in _scatter_probe_keys:
                if _pk not in full_sd:
                    continue
                _g = full_sd[_pk]
                _c = cnt[_pk]
                if _g.ndim < 1 or not np.issubdtype(_g.dtype, np.floating):
                    continue
                _ax = tuple(range(1, _c.ndim)) if _c.ndim > 1 else None
                _row_cov = (_c > 0).any(axis=_ax) if _ax is not None else (_c > 0)
                _n_out = int(_row_cov.shape[0])
                _n_zero = int((~_row_cov).sum())
                _new = acc[_pk].copy()
                _m = _c > 0
                if np.any(_m):
                    _new[_m] = _new[_m] / _c[_m]
                _new[~_m] = _g[~_m]
                _delta = np.abs(_new - _g)
                _cov_d = float(_delta[_row_cov].mean()) if _row_cov.any() else 0.0
                _unc_d = float(_delta[~_row_cov].mean()) if (~_row_cov).any() else 0.0
                logger.info(
                    f"[SCATTER-APPLY] rnd={rnd} {_pk}: out_ch={_n_out} cnt0_ch={_n_zero} "
                    f"(coverage={100.0*(_n_out-_n_zero)/max(1,_n_out):.0f}%) "
                    f"mean|delta|_covered={_cov_d:.2e} mean|delta|_uncovered={_unc_d:.2e}"
                    + ("  <-- STALE CHANNELS (no tier scattered here)" if _n_zero > 0 else ""))

        for k in self._all_full_keys:
            g_arr = full_sd[k]
            if not np.issubdtype(g_arr.dtype, np.floating):
                continue

            mask = cnt[k] > 0
            if np.any(mask):
                avg = acc[k].copy()
                avg[mask] = avg[mask] / cnt[k][mask]
                avg[~mask] = g_arr[~mask]
                full_sd[k] = avg.astype(g_arr.dtype)

        _ema_beta = float(__import__("os").environ.get("SNOWFL_SERVER_EMA", "0") or "0")
        if _ema_beta > 0.0 and getattr(self, "_snip_any", False):
            _ema_beta = float(__import__("os").environ.get("SNOWFL_SERVER_EMA_SNIP", str(_ema_beta)) or _ema_beta)
        _ema_gate = float(__import__("os").environ.get("SNOWFL_EMA_COVER_GATE", "0") or "0")
        _snip_gate_aware = (__import__("os").environ.get("SNOWFL_EMA_GATE_SNIPAWARE", "0") == "1")
        _ema_gate_quantile = float(__import__("os").environ.get("SNOWFL_EMA_GATE_QUANTILE", "0") or "0")
        _gate_rawcov = (__import__("os").environ.get("SNOWFL_EMA_GATE_RAWCOV", "0") == "1")
        _disp_gate = (__import__("os").environ.get("SNOWFL_EMA_DISP_GATE", "0") == "1")
        _disp_pctl = float(__import__("os").environ.get("SNOWFL_EMA_DISP_PCTL", "50") or "50")
        _ema_mature = int(float(__import__("os").environ.get("SNOWFL_EMA_MATURE_ROUNDS", "0") or "0"))
        _ema_warmup_rnd = int(float(__import__("os").environ.get("SNOWFL_EMA_WARMUP_RND", "0") or "0"))
        if not hasattr(self, "_ema_cover_rounds"):
            self._ema_cover_rounds = {}
        if _ema_mature <= 0 and _ema_gate > 0.0 and getattr(self, "_snip_any", False):
            _ema_mature = int(float(__import__("os").environ.get("SNOWFL_EMA_MATURE_AUTO", "5") or "5"))
        if _ema_beta > 0.0 and _ema_gate > 0.0:
            _covsrc = cnt_raw if _gate_rawcov else cnt
            for _ck in self._all_full_keys:
                if _ck in _covsrc:
                    _ckcov = _covsrc[_ck]
                    _ccr = self._ema_cover_rounds.get(_ck)
                    if _ccr is None or tuple(_ccr.shape) != tuple(_ckcov.shape):
                        _ccr = np.zeros(_ckcov.shape, dtype=np.int32)
                    self._ema_cover_rounds[_ck] = _ccr + (_ckcov > 0).astype(np.int32)
        if _ema_beta > 0.0 and rnd >= _ema_warmup_rnd and getattr(self, "_last_global_params", None) is not None:
            try:
                _prev = parameters_to_weights(self._last_global_params)
                if len(_prev) == len(self._all_full_keys):
                    _nb = 0; _ngated = 0; _ntot = 0; _ndisp = 0
                    for _i, _k in enumerate(self._all_full_keys):
                        _gp = full_sd[_k]
                        if ".running_" in _k or _k.endswith("num_batches_tracked"):
                            continue
                        if not (np.issubdtype(_gp.dtype, np.floating) and tuple(_prev[_i].shape) == tuple(_gp.shape)):
                            continue
                        if _ema_gate > 0.0 and (_k in cnt) and (tuple(cnt[_k].shape) == tuple(_gp.shape)):
                            _cov = cnt_raw[_k] if (_gate_rawcov and (_k in cnt_raw)) else cnt[_k]
                            if _ema_gate_quantile > 0.0:
                                _pos = _cov[_cov > 0]
                                if _pos.size > 0 and float(_pos.min()) < float(_pos.max()):
                                    _thr = float(np.percentile(_pos, _ema_gate_quantile))
                                    _lowcov = _cov <= np.float32(_thr)
                                else:
                                    _lowcov = np.zeros(_cov.shape, dtype=bool)
                            elif _snip_gate_aware:
                                _pos = _cov[_cov > 0]
                                _cmax = float(np.median(_pos)) if _pos.size > 0 else float(_cov.max())
                                _lowcov = _cov < (np.float32(_ema_gate) * np.float32(_cmax))
                            else:
                                _cmax = float(_cov.max())
                                _lowcov = _cov < (np.float32(_ema_gate) * np.float32(_cmax))
                            if _disp_gate and (_k in acc2) and (tuple(acc2[_k].shape) == tuple(_gp.shape)):
                                _cw = np.maximum(cnt[_k], np.float32(1e-8))
                                _mean = acc[_k] / _cw
                                _var = np.maximum(acc2[_k] / _cw - _mean ** 2, np.float32(0.0))
                                _disp = np.sqrt(_var) / (np.abs(_mean) + np.float32(1e-8))
                                _dpos = _disp[_cov > 0]
                                if _dpos.size == 0:
                                    _hi_disp = np.ones(_cov.shape, dtype=bool)
                                else:
                                    _dthr = float(np.percentile(_dpos.ravel(), _disp_pctl))
                                    _hi_disp = _disp > np.float32(_dthr)
                                _undef = _cov <= np.float32(1.0)
                                _snip_no_undef = (getattr(self, "_snip_any", False)
                                                  and __import__("os").environ.get("SNOWFL_EMA_SNIP_NO_UNDEF", "1") == "1")
                                _lowcov = _lowcov & (_hi_disp if _snip_no_undef else (_hi_disp | _undef))
                                _ndisp += int(_lowcov.sum())
                            if _ema_mature > 0:
                                _cr = self._ema_cover_rounds.get(_k)
                                if _cr is not None and tuple(_cr.shape) == tuple(_cov.shape):
                                    _lowcov = _lowcov & (_cr >= np.int32(_ema_mature))
                            _b = np.where(_lowcov, np.float32(_ema_beta), np.float32(0.0))
                            _ngated += int(_lowcov.sum()); _ntot += int(_gp.size)
                        else:
                            _b = np.float32(_ema_beta)
                        full_sd[_k] = (_b * _prev[_i].astype(np.float32)
                                       + (1.0 - _b) * _gp.astype(np.float32)).astype(_gp.dtype)
                        _nb += 1
                    _gmode = (f"quantile{_ema_gate_quantile:.0f}" if _ema_gate_quantile > 0.0
                              else ("median" if _snip_gate_aware else "max")) + ("/rawcov" if _gate_rawcov else "/cnt")
                    if _disp_gate:
                        _gmode += f"+disp(P{_disp_pctl:.0f})"
                    if _ema_mature > 0:
                        _gmode += f"+mature(K{_ema_mature})"
                    print(f"[SERVER][EMA] rnd={rnd}: blended {_nb} tensors beta={_ema_beta:.2f} "
                          f"cover_gate={_ema_gate:.1f} gate_mode={_gmode} gated_elems={_ngated}/{_ntot} "
                          + (f"disp_gated={_ndisp}/{_ntot} " if _disp_gate else "")
                          + f"({'coverage-gated: deep channels only' if _ema_gate>0 else 'uniform'})")
            except Exception as _e:
                logger.warning(f"[SERVER][EMA] blend skipped: {_e}")

        new_full_list = [full_sd[k] for k in self._all_full_keys]
        new_params = weights_to_parameters(new_full_list)
        self._last_global_params = new_params

        train_summary = {}
        for _, fit_res in results:
            if not fit_res.metrics:
                continue
            for m, v in fit_res.metrics.items():
                try:
                    train_summary.setdefault(m, []).append(float(v))
                except (ValueError, TypeError):
                    pass
        metrics = {f"mean_{k}": float(np.mean(v)) for k, v in train_summary.items() if v}

        return new_params, metrics

    def evaluate(self, parameters, partition="test"):
        if self.eval_fn is None:
            return None

        def _resolve_blk_to_exit(exit_i: int, blk_val: int) -> int:
            if int(blk_val) >= 0:
                return int(blk_val)
            arch_fn  = get_func_from_config(self.net_config)
            probe_args = copy.deepcopy(self.net_config.args)
            probe_args.pop("depth", None)
            probe = arch_fn(device="cpu", **probe_args)
            try:
                full_depth = sum(len(s) for s in getattr(probe, "layers", []))
                if full_depth and full_depth > 0:
                    return full_depth - 1
            except Exception:
                pass
            try:
                vals = [int(x) for x in getattr(probe, "blks_to_exit", []) if int(x) >= 0]
                if vals:
                    return max(vals)
            except Exception:
                pass
            return 0

        logs, losses, accs = {}, [], []

        for exit_i in range(self.no_of_exits):
            keys_full   = list(self.exit_full_sd_keys[exit_i])
            blk_to_exit = _resolve_blk_to_exit(exit_i, int(self.blks_to_exit[exit_i]))

            width_scale = 1.0
            for attr in ("width_scaling", "tier_widths", "tier_width_scaling", "exit_width_scaling"):
                w = getattr(self, attr, None)
                if w is not None:
                    try:
                        width_scale = float(w[exit_i]); break
                    except Exception:
                        pass
            if width_scale == 1.0:
                try:
                    width_scale = float(self.ckp.config.app.args.width_scaling[exit_i])
                except Exception:
                    width_scale = 1.0

            is_snip_exit = (
                getattr(self, '_snip_any', False)
                and exit_i < len(getattr(self, 'pruning_mode', []))
                and str(self.pruning_mode[exit_i]).lower() == 'snip'
            )

            import os as _os_eval_hp
            _eval_no_hp = (_os_eval_hp.environ.get("SNOWFL_EVAL_NO_HARDPRUNE", "1") != "0")
            if is_snip_exit and _eval_no_hp:
                import os as _os_bn_recal_a
                _args_a = getattr(getattr(self.ckp, "config", None), "app", None)
                _static_bn_a = True if _args_a is None else bool(getattr(getattr(_args_a, "args", None), "static_bn", True))
                _cbe_a = getattr(self, "_calibrated_bn_by_exit", None)
                _server_recal_active = (
                    (not _static_bn_a)
                    and (_os_bn_recal_a.environ.get("SNOWFL_BN_SERVER_RECAL", "") == "1"
                         or _os_bn_recal_a.environ.get("SNOWFL_BN_MODE", "") == "tier_batchstat")
                    and isinstance(_cbe_a, dict) and bool(_cbe_a.get(exit_i))
                )
                if _server_recal_active:
                    try:
                        keys_full    = list(self.exit_full_sd_keys[exit_i])
                        local_w_full = self._get_full_exit_weights(exit_i, parameters)
                        print(f"[EVAL][SNIP-recal] exit {exit_i}: w={width_scale:.3f} "
                              f"keys={len(keys_full)} (full-exit keys + calibrated BN + running buffers)")
                    except Exception as e:
                        print(f"[EVAL][SNIP-recal] exit {exit_i}: recal path failed ({e}); "
                              f"narrow get_personalized fallback")
                        keys_full    = list(self.exit_local_sd_keys[exit_i])
                        local_w_full = self.get_personalized_exit_weights(exit_i, parameters)
                else:
                    try:
                        keys_full    = list(self.exit_local_sd_keys[exit_i])
                        local_w_full = self.get_personalized_exit_weights(exit_i, parameters)
                        print(f"[EVAL][CAUSE1][SNIP-narrow] exit {exit_i}: w={width_scale:.3f} "
                              f"keys={len(keys_full)} (== client build-once; no full-width)")
                    except Exception as e:
                        print(f"[EVAL][CAUSE1][SNIP-narrow] exit {exit_i}: narrow path failed ({e}); "
                              f"_get_full_exit_weights fallback")
                        local_w_full = self._get_full_exit_weights(exit_i, parameters)
            elif is_snip_exit:
                try:
                    arrs = parameters_to_weights(parameters)
                    if len(arrs) == len(self._all_full_keys):
                        full_sd = dict(zip(self._all_full_keys, arrs))
                    else:
                        full_sd = self._wire_to_full_sd(parameters, where="evaluate(snip_full)")

                    arch_fn_eval = get_func_from_config(self.net_config)
                    full_args = copy.deepcopy(self.net_config.args)
                    full_args["depth"] = blk_to_exit + 1
                    full_args["blks_to_exit"] = self.blks_to_exit[:exit_i + 1]
                    full_args["no_of_exits"] = exit_i + 1
                    full_args["width_scale"] = 1.0
                    probe_full = arch_fn_eval(device="cpu", **full_args)
                    probe_keys = list(probe_full.state_dict().keys())
                    head_pref = f"exit_heads.{exit_i}."
                    keys_full = [k for k in probe_keys if (not k.startswith("exit_heads.")) or k.startswith(head_pref)]
                    del probe_full

                    local_w_full = []
                    for k in keys_full:
                        if k in full_sd:
                            local_w_full.append(np.asarray(full_sd[k]) if not isinstance(full_sd[k], np.ndarray) else full_sd[k])
                        else:
                            local_w_full.append(np.zeros(1, dtype=np.float32))

                    width_scale = 1.0
                    print(f"[EVAL][SNIP] exit {exit_i}: Sending {len(local_w_full)} full-width weights")
                except Exception as e:
                    print(f"[EVAL][SNIP] exit {exit_i}: Full-width failed ({e}), falling back")
                    local_w_full = self._get_full_exit_weights(exit_i, parameters)
            else:
                try:
                    local_w_full = self._get_full_exit_weights(exit_i, parameters)
                except Exception as e:
                    print(f"[EVAL]_get_full_exit_weights failed for exit {exit_i}: {e}, falling back to full_sd")
                    full_sd = self._wire_to_full_sd(parameters, where="evaluate(full)")
                    local_w_full = [full_sd[k] for k in keys_full]

            res = self.eval_fn(local_w_full, partition, exit_i, blk_to_exit, keys_full, width_scale)
            if res is None:
                continue

            loss_i, m = res
            if isinstance(m, dict):
                logs.update(m)

            lk = f"centralized_{partition}_exit{exit_i}_loss"
            ak = f"centralized_{partition}_exit{exit_i}_acc"
            logs.setdefault(lk, float(loss_i))
            losses.append(float(logs[lk]))
            if ak in logs:
                accs.append(float(logs[ak]))

        if losses:
            logs[f"centralized_{partition}_exit_all_loss"] = float(np.mean(losses))
        if accs:
            logs[f"centralized_{partition}_exit_all_acc"] = float(np.mean(accs))
            logs[f"centralized_{partition}_exit_all_nexits"] = int(len(accs))
            _noe = int(getattr(self, "no_of_exits", len(accs)) or len(accs))
            if len(accs) != _noe:
                logger.warning(f"[EVAL][X6] {partition} exit_all averaged {len(accs)} exits != "
                               f"no_of_exits={_noe} -> exit_all NOT comparable this round")

        return logs.get(f"centralized_{partition}_exit_all_loss", 0.0), logs

    def get_personalized_exit_weights(self, exit_i: int, parameters: Parameters):
        arrs = parameters_to_weights(parameters)
        keys_exit = self.exit_local_sd_keys[exit_i]
        n = len(arrs)

        if n == len(keys_exit):
            return arrs

        if n == len(self._all_full_keys):
            src_map = dict(zip(self._all_full_keys, arrs))
        elif n == len(self.global_sd_keys):
            src_map = dict(zip(self.global_sd_keys, arrs))
        else:
            raise ValueError(
                f"get_personalized_exit_weights: unexpected length {n} "
                f"(exit {exit_i} expects {len(keys_exit)} or full {len(self._all_full_keys)} "
                f"or trainable {len(self.global_sd_keys)})"
            )

        width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
        use_snip = (
            self._snip_any
            and exit_i < len(self.pruning_mode)
            and str(self.pruning_mode[exit_i]).lower() == "snip"
            and exit_i in self._exit_index_map
            and width_scale < 0.999
        )

        if use_snip:
            return self._extract_snip_dense(exit_i, src_map, keys_exit)
        else:
            idx_map = {k: v for k, v in self._prefix_param_idxs[exit_i].items() if k in keys_exit}

        pruned = prune(src_map, idx_map)
        return [pruned.get(k, src_map[k]) for k in keys_exit]

    def _get_full_exit_weights(self, exit_i: int, parameters):
        arrs = parameters_to_weights(parameters)
        keys_full = self.exit_full_sd_keys[exit_i]
        n = len(arrs)

        if n == len(self._all_full_keys):
            src_map = dict(zip(self._all_full_keys, arrs))
        elif n == len(self.global_sd_keys):
            src_map = dict(zip(self.global_sd_keys, arrs))
        else:
            raise ValueError(
                f"_get_full_exit_weights: unexpected length {n} "
                f"(exit {exit_i} expects full {len(self._all_full_keys)} "
                f"or trainable {len(self.global_sd_keys)})"
            )

        _by_exit = getattr(self, '_calibrated_bn_by_exit', None)
        cached_bn = (_by_exit.get(exit_i) if isinstance(_by_exit, dict) else None) or getattr(self, '_calibrated_bn_buffers', None)
        bn_keys_added = []
        if cached_bn:
            for k, v in cached_bn.items():
                is_exit_head_bn = k.startswith("exit_heads.")
                if is_exit_head_bn:
                    head_idx = int(k.split(".")[1]) if k.split(".")[1].isdigit() else -1
                    if head_idx > exit_i:
                        continue

                if k not in src_map:
                    src_map[k] = v.numpy() if hasattr(v, 'numpy') else np.asarray(v)
                    bn_keys_added.append(k)
                else:
                    src_map[k] = v.numpy() if hasattr(v, 'numpy') else np.asarray(v)

        width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0

        use_snip = (
            self._snip_any
            and exit_i < len(self.pruning_mode)
            and str(self.pruning_mode[exit_i]).lower() == "snip"
            and exit_i in getattr(self, "param_idxs", {})
            and width_scale < 0.999
        )

        if use_snip:
            return self._extract_snip_dense(exit_i, src_map, keys_full)
        else:
            idx_map = self._prefix_param_idxs.get(exit_i, {})

        result = []
        for k in keys_full:
            if k not in src_map:
                raise KeyError(f"Key {k} not found in source map for exit {exit_i}")

            arr = np.asarray(src_map[k])

            if k in idx_map:
                idx_list = idx_map[k]
                t = torch.from_numpy(arr)
                for d, idx in enumerate(idx_list):
                    if idx is not None and d < t.ndim:
                        idx = idx.to(t.device)
                        if idx.max() < t.shape[d]:
                            t = t.index_select(d, idx)
                arr = t.numpy()
            else:
                if arr.ndim == 1 and width_scale < 1.0:
                    snip_bn_done = False
                    if use_snip and not k.endswith('num_batches_tracked'):
                        conv_key = None

                        if k.startswith('bn1.'):
                            conv_key = 'conv1.weight'
                        else:
                            m = _re.match(r'(layers\.\d+\.\d+\.)bn(\d+)\.(.*)', k)
                            if m:
                                conv_key = f"{m.group(1)}conv{m.group(2)}.weight"

                            if conv_key is None:
                                m = _re.match(r'(layers\.\d+\.\d+\.downsample\.)1\.(.*)', k)
                                if m:
                                    conv_key = f"{m.group(1)}0.weight"

                            if conv_key is None:
                                m = _re.match(r'(exit_heads\.\d+\.features\.)(\d+)\.(.*)', k)
                                if m:
                                    bn_feat_idx = int(m.group(2))
                                    if bn_feat_idx > 0:
                                        conv_key = f"{m.group(1)}{bn_feat_idx - 1}.weight"

                        if conv_key and conv_key in idx_map:
                            out_idx = idx_map[conv_key][0]
                            if out_idx is not None:
                                t = torch.from_numpy(arr)
                                if out_idx.max() < t.shape[0]:
                                    arr = t.index_select(0, out_idx).numpy()
                                    snip_bn_done = True

                    if not snip_bn_done:
                        c = max(1, math.floor(arr.shape[0] * width_scale))
                        arr = arr[:c]

            result.append(arr)

        return result
