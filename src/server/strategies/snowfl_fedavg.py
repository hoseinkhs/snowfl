import logging, copy
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
from flwr.common import Parameters, Scalar, FitRes, parameters_to_weights
from flwr.server.client_proxy import ClientProxy
from flwr.common import FitIns, weights_to_parameters
import hashlib
from src.server.strategies.scalefl_fedavg import ScaleFLFedAvg
from typing import DefaultDict
from collections import defaultdict
import random
import torch
import json

logger = logging.getLogger(__name__)


def _scatter_snip_4d(acc: torch.Tensor, count: torch.Tensor,
                     local: torch.Tensor, out_idx: List[int], in_idx: List[int],
                     weight: float) -> None:
    out_t = torch.as_tensor(out_idx, dtype=torch.long)
    in_t = torch.as_tensor(in_idx, dtype=torch.long)

    if out_t.numel() == 0 or in_t.numel() == 0:
        return
    if out_t.max() >= acc.shape[0] or in_t.max() >= acc.shape[1]:
        logger.warning(f"_scatter_snip_4d: index out of bounds, out_max={out_t.max()}/{acc.shape[0]}, in_max={in_t.max()}/{acc.shape[1]}")
        return
    if local.shape[0] != len(out_idx) or local.shape[1] != len(in_idx):
        logger.warning(f"_scatter_snip_4d: shape mismatch local={local.shape} vs out_idx={len(out_idx)}, in_idx={len(in_idx)}")
        return

    acc[out_t.view(-1, 1), in_t.view(1, -1), :, :] += local * weight
    count[out_t.view(-1, 1), in_t.view(1, -1), :, :] += weight


def _scatter_snip_1d(acc: torch.Tensor, count: torch.Tensor,
                     local: torch.Tensor, out_idx: List[int],
                     weight: float) -> None:
    out_t = torch.as_tensor(out_idx, dtype=torch.long)

    if out_t.numel() == 0:
        return
    if out_t.max() >= acc.shape[0]:
        logger.warning(f"_scatter_snip_1d: index out of bounds, max={out_t.max()}/{acc.shape[0]}")
        return
    if local.shape[0] != len(out_idx):
        logger.warning(f"_scatter_snip_1d: shape mismatch local={local.shape[0]} vs out_idx={len(out_idx)}")
        return

    acc[out_t] += local * weight
    count[out_t] += weight


def _scatter_snip_2d(acc: torch.Tensor, count: torch.Tensor,
                     local: torch.Tensor, in_idx: List[int],
                     weight: float) -> None:
    in_t = torch.as_tensor(in_idx, dtype=torch.long)

    if in_t.numel() == 0:
        return
    if in_t.max() >= acc.shape[1]:
        logger.warning(f"_scatter_snip_2d: index out of bounds, max={in_t.max()}/{acc.shape[1]}")
        return
    if local.shape[1] != len(in_idx):
        logger.warning(f"_scatter_snip_2d: shape mismatch local={local.shape[1]} vs in_idx={len(in_idx)}")
        return

    acc[:, in_t] += local * weight
    count[:, in_t] += weight


def _scatter_snip_2d_both(acc: torch.Tensor, count: torch.Tensor,
                          local: torch.Tensor, out_idx: List[int], in_idx: List[int],
                          weight: float) -> None:
    out_t = torch.as_tensor(out_idx, dtype=torch.long)
    in_t = torch.as_tensor(in_idx, dtype=torch.long)
    if out_t.numel() == 0 or in_t.numel() == 0:
        return
    if out_t.max() >= acc.shape[0] or in_t.max() >= acc.shape[1]:
        logger.warning(f"_scatter_snip_2d_both: index OOB out_max={out_t.max()}/{acc.shape[0]} "
                       f"in_max={in_t.max()}/{acc.shape[1]}")
        return
    if local.shape[0] != len(out_idx) or local.shape[1] != len(in_idx):
        logger.warning(f"_scatter_snip_2d_both: shape mismatch local={tuple(local.shape)} "
                       f"vs out_idx={len(out_idx)}, in_idx={len(in_idx)}")
        return
    acc[out_t.view(-1, 1), in_t.view(1, -1)] += local * weight
    count[out_t.view(-1, 1), in_t.view(1, -1)] += weight


class SNOWFLFedAvg(ScaleFLFedAvg):
    def __init__(
        self,
        *args,
        bn_sync_every: int = 0,
        bn_bootstrap: bool = False,
        bn_calib_source: str = "val",
        bn_calib_batches: int = 400,
        bn_on_regroup: bool = False,
        owen_agg_warmup: int = 5,
        runtime_owen_schedule: bool = True,
        owen_decouple_schedule: bool = False,
        enable_v101_isolation: bool = False,
        owen_clip_floor: float = 0.5,
        owen_clip_ceil: float = 2.0,
        owen_agg_mode: str = "clip",
        owen_agg_tau: float = 1.0,
        owen_agg_ramp_rounds: int = 50,
        checkpoint_dir: str = "",
        checkpoint_every: int = 25,
        load_checkpoint_path: str = "",
        per_exit_floor_scale: float = 0.0,
        owen_value_amplify: float = 1.0,
        owen_shrink: float = 1.0,
        owen_enabled: bool = True,
        byzantine_frac: float = 0.0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._central_snip_enabled = False
        self._snip_mask_by_width: Dict[float, dict] = {}

        self.bn_sync_every    = int(max(0, bn_sync_every))
        self.bn_bootstrap     = bool(bn_bootstrap)
        self.bn_calib_source  = str(bn_calib_source).lower()
        self.bn_calib_batches = int(max(1, bn_calib_batches))
        self.bn_on_regroup    = bool(bn_on_regroup)
        self.owen_agg_warmup  = int(max(0, owen_agg_warmup))
        self.runtime_owen_schedule = bool(runtime_owen_schedule)
        self.owen_decouple_schedule = bool(owen_decouple_schedule)
        self.enable_v101_isolation = bool(enable_v101_isolation)
        self.owen_clip_floor  = float(owen_clip_floor)
        self.owen_clip_ceil   = float(owen_clip_ceil)
        self.owen_agg_mode    = str(owen_agg_mode).lower()
        self.owen_agg_tau     = float(owen_agg_tau)
        self.owen_agg_ramp_rounds = int(max(1, owen_agg_ramp_rounds))
        self.checkpoint_dir   = str(checkpoint_dir)
        self.checkpoint_every = int(max(1, checkpoint_every))
        self.load_checkpoint_path = str(load_checkpoint_path)
        self._checkpoint_loaded = False
        self.per_exit_floor_scale = float(per_exit_floor_scale)
        self.owen_value_amplify   = float(owen_value_amplify)
        self.owen_shrink          = float(owen_shrink)
        self.owen_enabled         = bool(owen_enabled)
        self.byzantine_frac       = float(byzantine_frac)

        self._bn_recal_next: Set[str] = set()
        self._sent_weights_cache: Dict[str, List] = {}
        self._client_mask_sig: Dict[str, str] = {}

        try:
            app_args = getattr(self.ckp.config.app, "args", None)
            self._central_snip_enabled = bool(getattr(app_args, "central_snip_on_server", False))

            pm = getattr(app_args, "pruning_mode", [])
            if isinstance(pm, str):
                import ast
                pm = ast.literal_eval(pm) if pm.startswith("[") else [pm]
            if any(str(m).lower() == "snip" for m in pm):
                self._snip_any = True
                logger.info("[SNOWFL]SNIP pruning enabled (identity block fix applied in snip_utils)")
            try:
                if self._arch_is_vit():
                    if self._snip_any:
                        logger.info("[SNOWFL][ViT] backbone=DeiT ViT (LayerNorm) + pruning_mode "
                                    "contains 'snip' -> using ViT linear-layer SNIP "
                                    "(attn heads + mlp units; embed_dim/residual stream kept full).")
                    else:
                        logger.info("[SNOWFL][ViT] backbone=DeiT ViT (LayerNorm); SNIP N/A on a "
                                    "Transformer (conv/recurrent-oriented) -> method REDUCES to "
                                    "structured WIDTH-SLICING via width_scaling (head/embed slice of "
                                    "the pretrained DeiT). No BatchNorm to calibrate (LayerNorm).")
            except Exception:
                pass
        except Exception:
            self._central_snip_enabled = False

    def initialize_parameters(self, client_manager):
        load_path = getattr(self, 'load_checkpoint_path', '')
        if load_path:
            import os
            if os.path.exists(load_path):
                try:
                    ckpt = torch.load(load_path, map_location='cpu')
                    self._maybe_load_checkpoint()
                    pl = ckpt.get('parameters')
                    if pl is not None:
                        from flwr.common import weights_to_parameters as w2p
                        logger.info(
                            f"[CHECKPOINT] initialize_parameters: loaded params from {load_path} "
                            f"(rnd_was={ckpt.get('rnd')}, keys={len(pl)})"
                        )
                        return w2p(pl)
                except Exception as e:
                    logger.error(f"[CHECKPOINT] initialize_parameters load failed: {e}; falling back to default init")
            else:
                logger.warning(f"[CHECKPOINT] load_checkpoint_path does not exist: {load_path}")
        return super().initialize_parameters(client_manager)

    def get_sent_weights_for_client(self, cid: str) -> Optional[List]:
        return self._sent_weights_cache.get(cid, None)


    def _bn_force_tracking(self, model):
        import torch, torch.nn as nn
        dev = next(model.parameters()).device
        for name, m in model.named_modules():
            if not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                continue
            if name.startswith("exit_heads."):
                continue
            m.track_running_stats = True
            nf = int(m.num_features)

            if getattr(m, "running_mean", None) is None:
                if hasattr(m, "running_mean"): delattr(m, "running_mean")
                m.register_buffer("running_mean", torch.zeros(nf, device=dev))
            else:
                m.running_mean = m.running_mean.to(dev)

            if getattr(m, "running_var", None) is None:
                if hasattr(m, "running_var"): delattr(m, "running_var")
                m.register_buffer("running_var", torch.ones(nf, device=dev))
            else:
                m.running_var = m.running_var.to(dev)

            if hasattr(m, "num_batches_tracked"):
                if getattr(m, "num_batches_tracked", None) is None:
                    if hasattr(m, "num_batches_tracked"): delattr(m, "num_batches_tracked")
                    m.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long, device=dev))
                else:
                    m.num_batches_tracked = m.num_batches_tracked.to(device=dev, dtype=torch.long)

    def _build_dataset_for_server(self):
        if hasattr(self, "_server_dataset") and self._server_dataset is not None:
            return self._server_dataset
        from src.utils import get_func_from_config
        data_cfg = self.ckp.config.data
        data_cls = get_func_from_config(data_cfg)
        self._server_dataset = data_cls(self.ckp, **data_cfg.args)
        return self._server_dataset

    def _owen_val_util_reset(self, rnd: int) -> None:
        import numpy as _np
        try:
            self._ovu_round = int(rnd)
            base_params = getattr(self, "_last_global_params", None)
            if base_params is None:
                base_params = self._ensure_full_global()
            base_arrs = parameters_to_weights(base_params)
            self._ovu_train_keys = list(getattr(self, "global_sd_keys", []))
            full_keys = list(self._all_full_keys)
            if len(base_arrs) == len(full_keys):
                _full_map = dict(zip(full_keys, base_arrs))
                self._ovu_base_train = [_np.asarray(_full_map[k]) for k in self._ovu_train_keys
                                        if k in _full_map]
                self._ovu_base_full_map = {k: _np.asarray(v) for k, v in _full_map.items()}
            elif len(base_arrs) == len(self._ovu_train_keys):
                self._ovu_base_train = [_np.asarray(a) for a in base_arrs]
                self._ovu_base_full_map = None
            else:
                self._ovu_base_train = [_np.asarray(a) for a in base_arrs]
                self._ovu_base_full_map = None
            self._ovu_train_shapes = [tuple(_np.asarray(a).shape) for a in self._ovu_base_train]
            self._ovu_train_numels = [int(_np.prod(s)) if s else 1 for s in self._ovu_train_shapes]
            self._ovu_exit_i = int(self.no_of_exits - 1)
            self._ovu_ok = True
            try:
                self._ovu_base_util = self._ovu_eval_utility(None)
                logger.info(f"[rnd {rnd}] U(empty)=utility(current global)={self._ovu_base_util:.4f}")
            except Exception as _be:
                self._ovu_base_util = None
                logger.warning(f"[rnd {rnd}] base-utility eval failed: {_be}; empty->0.0 fallback")
        except Exception as _e:
            logger.warning(f"[owen_val_util] reset failed rnd={rnd}: {_e}; utility disabled this round")
            self._ovu_ok = False

    def owen_val_utility(self, coal, group_rep) -> float:
        import numpy as _np
        import torch as _torch
        if not getattr(self, "_ovu_ok", False):
            return 0.0
        if not coal:
            _b = getattr(self, "_ovu_base_util", None)
            return float(_b) if _b is not None else 0.0
        try:
            D = int(sum(self._ovu_train_numels))
            flat = None
            for g in coal:
                rep = group_rep.get(int(g), None)
                if rep is None:
                    continue
                v = rep.detach().cpu().view(-1).float()
                if v.numel() != D:
                    if v.numel() > D:
                        v = v[:D]
                    else:
                        v = _torch.nn.functional.pad(v, (0, D - v.numel()))
                flat = v if flat is None else (flat + v)
            if flat is None:
                return 0.0
            _wsum = getattr(self, "_ovu_group_wsum", {}) or {}
            _W = sum(float(_wsum.get(int(g), 0.0)) for g in coal)
            if _W > 1e-9:
                flat = flat / _W
            else:
                flat = flat / float(max(1, len(coal)))
                if not getattr(self, "_ovu_warned_wsum", False):
                    logger.warning("[owen_val_util] group wsum missing/zero -> dividing summed "
                                   "rep by |coal| as fallback (check _rep_wsum handoff)")
                    self._ovu_warned_wsum = True
            flat_np = flat.numpy()
            new_train = {}
            off = 0
            for k, shp, m, base in zip(self._ovu_train_keys, self._ovu_train_shapes,
                                       self._ovu_train_numels, self._ovu_base_train):
                seg = flat_np[off:off + m].reshape(shp) if m > 0 else flat_np[off:off + m]
                off += m
                new_train[k] = (base.astype(_np.float32) + seg.astype(_np.float32)).astype(base.dtype)
            return self._ovu_eval_utility(new_train)
        except Exception as _e:
            logger.warning(f"[owen_val_util] utility eval failed for coal={coal}: {_e}")
            return 0.0

    def _ovu_eval_utility(self, new_train) -> float:
        import numpy as _np
        if self._ovu_base_full_map is not None:
            full_map = dict(self._ovu_base_full_map)
            for k, v in (new_train or {}).items():
                full_map[k] = v
            full_list = [full_map[k] for k in self._all_full_keys]
            agg_params = weights_to_parameters(full_list)
        else:
            _train_src = (new_train or {k: b for k, b in zip(self._ovu_train_keys, self._ovu_base_train)})
            _tmp_params = weights_to_parameters([_train_src[k] for k in self._ovu_train_keys])
            try:
                _full_sd_dict = self._wire_to_full_sd(_tmp_params, where="owen_val_utility")
                full_list = [_np.asarray(_full_sd_dict[k]) for k in self._all_full_keys]
                agg_params = weights_to_parameters(full_list)
            except Exception:
                agg_params = _tmp_params
        if self.eval_fn is None:
            return 0.0
        exit_i = int(self._ovu_exit_i)
        keys_full = list(self.exit_full_sd_keys[exit_i])
        blk_to_exit = int(self.blks_to_exit[exit_i])
        if blk_to_exit < 0:
            blk_to_exit = max(0, exit_i)
        width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
        arrs = parameters_to_weights(agg_params)
        full_sd = dict(zip(self._all_full_keys, arrs)) if len(arrs) == len(self._all_full_keys) else None
        if full_sd is not None:
            local_w_full = [full_sd[k] for k in keys_full if k in full_sd]
        else:
            local_w_full = self._get_full_exit_weights(exit_i, agg_params)
        res = self.eval_fn(local_w_full, "val", exit_i, blk_to_exit, keys_full, width_scale)
        if res is None:
            return 0.0
        loss_i, _m = res
        try:
            _all = (_m or {}).get("_all_exit_losses", None)
            if isinstance(_all, dict) and len(_all) >= 2:
                _ls = [float(v) for v in _all.values() if v == v]
                if _ls:
                    return -float(sum(_ls) / len(_ls))
        except Exception:
            pass
        return -float(loss_i)

    def compute_owen_val_grad(self):
        import numpy as _np
        try:
            app = getattr(self, "_bound_app", None)
            if app is None or self.eval_fn is None:
                return None
            base_params = getattr(self, "_last_global_params", None) or self._ensure_full_global()
            arrs = parameters_to_weights(base_params)
            exit_i = int(self.no_of_exits - 1)
            keys_full = list(self.exit_full_sd_keys[exit_i])
            blk_to_exit = int(self.blks_to_exit[exit_i]); blk_to_exit = blk_to_exit if blk_to_exit >= 0 else max(0, exit_i)
            width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
            full_sd = dict(zip(self._all_full_keys, arrs)) if len(arrs) == len(self._all_full_keys) else None
            if full_sd is not None:
                local_w_full = [full_sd[k] for k in keys_full if k in full_sd]
            else:
                local_w_full = self._get_full_exit_weights(exit_i, base_params)
            _ = self.eval_fn(local_w_full, "val", exit_i, blk_to_exit, keys_full, width_scale)
            gdict = app.owen_val_grad_dict(keys_full, local_w_full)
            if not gdict:
                return None
            tkeys = list(getattr(self, "global_sd_keys", []))
            segs = []
            for k in tkeys:
                g = gdict.get(k, None)
                if g is None:
                    return None
                segs.append(_np.asarray(g, dtype=_np.float32).reshape(-1))
            if not segs:
                return None
            vg = _np.concatenate(segs).astype(_np.float32)
            n = float(_np.linalg.norm(vg))
            return (vg / n) if n > 0 else None
        except Exception as _e:
            logger.warning(f"[OWEN-VALTARG] compute_owen_val_grad failed: {_e} -> consensus target")
            return None

    def _load_trainables_by_key(self, model, weights_np_list):
        try:
            keys = list(self.global_sd_keys)
        except Exception:
            keys = list(getattr(model, "trainable_state_dict_keys", []))
        from src.models.model_utils import set_partial_weights
        set_partial_weights(model, keys, weights_np_list)

    def _server_bn_recal_apply(self, new_params):
        import torch, numpy as np
        import torch.nn as nn
        from flwr.common import parameters_to_weights, weights_to_parameters
        from src.utils import get_func_from_config
        from src.models.model_utils import prune

        args = getattr(self.ckp.config.app, "args", None)
        static_bn = True if args is None else bool(getattr(args, "static_bn", True))
        if static_bn:
            logger.info("[SERVER][BN] static_bn=True (ScaleFL mode, CANONICAL), skipping server BN recal "
                        "-> cross-tier BN blend is NOT reached (BN = batch-stat == ScaleFL)")
            return new_params

        logger.warning("[SERVER][BN][NON-CANONICAL] static_bn=False -> server BN recal is ACTIVE. "
                       "Registry BN#1 warns the per-tier recal can cross-tier-blend running stats. "
                       "Verify this arm INTENDS server recal (set app.args.static_bn=True to disable).")

        import os as _os_bn_mode
        _bn_mode = str(_os_bn_mode.environ.get("SNOWFL_BN_MODE", "")).strip().lower()
        _tier_batchstat = (_bn_mode == "tier_batchstat")
        if _tier_batchstat:
            logger.info("[SERVER][BN] SNOWFL_BN_MODE=tier_batchstat -> per-tier large-calib "
                        "batch-stat recal (trunk+head CMA).")

        do_bn = True if args is None else bool(getattr(args, "server_bn_during_agg", True))
        if not do_bn:
            return new_params

        if hasattr(self, "_arch_is_recurrent") and self._arch_is_recurrent():
            logger.info("[SERVER][BN] recurrent arch (no BatchNorm) -> skipping server BN recal")
            return new_params

        if hasattr(self, "_arch_is_vit") and self._arch_is_vit():
            logger.info("[SERVER][BN] ViT/LayerNorm arch (no BatchNorm running stats) -> skipping server BN recal")
            return new_params

        bn_src = str(getattr(self, "bn_calib_source", "val")).lower()
        try:
            bn_batches = int(getattr(self, "bn_calib_batches", 400))
        except Exception:
            bn_batches = 400
        try:
            bs_eval = int(getattr(self.ckp.config.app.eval_fn, "batch_size", 128))
        except Exception:
            bs_eval = 128

        net_cfg = self.ckp.config.models.net
        arch_fn = get_func_from_config(net_cfg)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        width_scaling = getattr(self, "width_scaling", [1.0])
        if not isinstance(width_scaling, (list, tuple)):
            width_scaling = [float(width_scaling)]
        n_tiers = len(width_scaling)

        pruning_mode = []
        try:
            pm = getattr(self.ckp.config.app.args, "pruning_mode", [])
            if isinstance(pm, str):
                import ast
                pruning_mode = ast.literal_eval(pm) if pm.startswith("[") else [pm] * n_tiers
            else:
                pruning_mode = list(pm)
        except Exception:
            pruning_mode = ["scale"] * n_tiers

        dataset = self._build_dataset_for_server()
        part = "val" if bn_src == "val" else "train"
        try:
            loader = dataset.get_dataloader(
                data_pool="server", partition=part,
                batch_size=bs_eval, augment=False, num_workers=0, shuffle=False
            )
        except Exception:
            loader = None

        if loader is None:
            logger.info("[SERVER][BN] No server/%s loader; scheduling client BN recal next round.", part)
            self._bn_recal_next = {"*"}
            return new_params

        data_batches = []
        for xb, _ in loader:
            if xb.dim() >= 4 and xb.size(1) == 1:
                xb = xb.expand(-1, 3, xb.shape[2], xb.shape[3])
            if xb.size(0) > 512:
                xb = xb[:512]
            data_batches.append(xb)
            if len(data_batches) >= bn_batches:
                break

        if not data_batches:
            logger.warning("[SERVER][BN] No data batches loaded")
            return new_params

        agg_list = parameters_to_weights(new_params)

        full_shadow = arch_fn(device='cpu', **net_cfg.args)

        self._bn_force_tracking(full_shadow)

        full_keys = list(full_shadow.state_dict().keys())
        payload_len = len(agg_list)

        bn_buffer_count = sum(1 for k in full_keys if 'running_mean' in k or 'running_var' in k)
        logger.info(f"[BN]full_keys={len(full_keys)}, payload_len={payload_len}, bn_buffers_in_keys={bn_buffer_count}")


        full_sd = full_shadow.state_dict()

        bn_keys_in_full_sd = [k for k in full_sd.keys() if 'running_mean' in k or 'running_var' in k]
        logger.info(f"[BN]full_sd BEFORE overwrite has {len(bn_keys_in_full_sd)} BN buffer keys")
        if bn_keys_in_full_sd:
            logger.info(f"[BN]  First 5 BN buffer keys: {bn_keys_in_full_sd[:5]}")
        else:
            logger.warning(f"[BN]  NO BN buffer keys! Sample keys: {list(full_sd.keys())[:10]}")

        original_keys = None

        if payload_len == len(full_keys):
            original_keys = full_keys
            for k, v in zip(full_keys, agg_list):
                full_sd[k] = torch.from_numpy(v)
            logger.info(f"[BN]Loaded {payload_len} params by position (full payload)")
        else:
            trainable_keys = getattr(self, '_all_full_keys', None)
            if trainable_keys is None:
                trainable_keys = self.exit_full_sd_keys.get(len(self.width_scaling) - 1, [])

            if len(trainable_keys) == payload_len:
                original_keys = trainable_keys
                for k, v in zip(trainable_keys, agg_list):
                    if k in full_sd:
                        full_sd[k] = torch.from_numpy(v)
                logger.info(f"[BN]Loaded {payload_len} trainable params by key name")
            else:
                logger.warning(f"[BN]Key mismatch: trainable_keys={len(trainable_keys) if trainable_keys else 'None'}, payload={payload_len}")
                trainable_in_sd = [k for k in full_sd.keys() if not ('running' in k or 'num_batches' in k)]
                original_keys = trainable_in_sd[:payload_len]
                for k, v in zip(original_keys, agg_list):
                    full_sd[k] = torch.from_numpy(v)
                logger.info(f"[BN]Loaded {payload_len} params by filtered position")

        bn_keys_after = [k for k in full_sd.keys() if 'running_mean' in k or 'running_var' in k]
        logger.info(f"[BN]full_sd AFTER overwrite has {len(bn_keys_after)} BN buffer keys")

        bn_accum = {}
        tier_populations = {}
        try:
            clients_exit = getattr(self, "clients_exit", {})
            for cid, lid in clients_exit.items():
                tier_populations[lid] = tier_populations.get(lid, 0) + 1
        except Exception:
            tier_populations = {i: 1 for i in range(n_tiers)}

        total_pop = sum(tier_populations.values()) or 1
        self._calibrated_bn_by_exit = {}

        logger.info(f"[SERVER][BN] Per-tier calibration: {n_tiers} tiers, {len(data_batches)} batches")

        for tier_idx in range(n_tiers):
            w_scale = float(width_scaling[tier_idx])
            logger.info(f"[BN]=== Starting tier {tier_idx}/{n_tiers}, w_scale={w_scale:.3f} ===")
            tier_weight = tier_populations.get(tier_idx, 1) / total_pop
            logger.info(f"[BN]Tier {tier_idx}: tier_weight={tier_weight:.4f}, population={tier_populations.get(tier_idx, 0)}")

            if tier_weight < 1e-6:
                logger.info(f"[BN]Tier {tier_idx}: SKIPPED (empty population)")
                continue

            mode = pruning_mode[tier_idx] if tier_idx < len(pruning_mode) else "scale"
            is_snip_tier = (str(mode).lower() in ("snip", "synflow") and w_scale < 0.999)
            logger.info(f"[BN]Tier {tier_idx}: mode={mode}, is_snip_tier={is_snip_tier}")

            tier_args = copy.deepcopy(net_cfg.args)
            if is_snip_tier:
                tier_args['width_scale'] = 1.0
            else:
                tier_args['width_scale'] = w_scale

            try:
                tier_shadow = arch_fn(device=dev, **tier_args)
            except Exception as e:
                logger.warning(f"[SERVER][BN] Failed to create tier {tier_idx} model: {e}")
                continue

            tier_sd = tier_shadow.state_dict()
            for k in tier_sd.keys():
                if k.startswith("exit_heads."):
                    continue
                if k in full_sd:
                    src = full_sd[k]
                    dst_shape = tier_sd[k].shape
                    if src.shape == dst_shape:
                        tier_sd[k] = src.clone()
                    else:
                        slices = tuple(slice(0, min(s, d)) for s, d in zip(src.shape, dst_shape))
                        try:
                            tier_sd[k] = src[slices].clone()
                        except Exception:
                            tier_sd[k] = src[:dst_shape[0]].clone() if src.dim() == 1 else src

            tier_shadow.load_state_dict(tier_sd, strict=False)

            if is_snip_tier:
                del tier_shadow
                try:
                    import numpy as np
                    from flwr.common import weights_to_parameters as _w2p

                    if not hasattr(self, '_snip_masks_by_exit') or tier_idx not in self._snip_masks_by_exit:
                        logger.info(f"[BN]Computing central SNIP masks for tier {tier_idx}")
                        self._snip_masks_by_exit = self._compute_central_masks_for_exits()
                        self._snip_mask_cache = copy.deepcopy(self._snip_masks_by_exit)

                    tier_mask = self._snip_masks_by_exit.get(tier_idx, {})
                    if 'conv1' in tier_mask:
                        expected_ch = int(16 * w_scale)
                        actual_ch = len(tier_mask['conv1'])
                        if actual_ch != expected_ch:
                            logger.warning(f"[BN]Tier {tier_idx}: mask has {actual_ch} conv1 channels, expected {expected_ch} for w={w_scale}")
                        else:
                            logger.info(f"[BN]Tier {tier_idx}: mask OK with {actual_ch} conv1 channels for w={w_scale}")

                    snip_args = copy.deepcopy(net_cfg.args)
                    snip_args['width_scale'] = 1.0
                    if hasattr(self, 'blks_to_exit') and tier_idx < len(self.blks_to_exit):
                        blk = int(self.blks_to_exit[tier_idx])
                        if blk < 0:
                            try:
                                probe = arch_fn(device='cpu', **net_cfg.args)
                                blk = sum(len(s) for s in getattr(probe, 'layers', [])) - 1
                                del probe
                            except Exception:
                                blk = 53
                        snip_args['depth'] = blk + 1
                        snip_args['no_of_exits'] = tier_idx + 1
                        if 'ee_layer_locations' in snip_args:
                            snip_args['ee_layer_locations'] = list(snip_args['ee_layer_locations'])[:tier_idx + 1]
                    snip_args['last_exit_only'] = False

                    snip_model = arch_fn(device=dev, **snip_args)

                    expected_c0 = snip_model.conv1.out_channels if hasattr(snip_model, 'conv1') else -1
                    logger.info(f"[BN]Tier {tier_idx}: w_scale={w_scale}, model expects conv1.out={expected_c0}")

                    if tier_idx in self._snip_masks_by_exit:
                        self._snip_mask_cache[tier_idx] = copy.deepcopy(self._snip_masks_by_exit[tier_idx])
                        logger.info(f"[BN]Tier {tier_idx}: Copied mask to _snip_mask_cache")

                    self._prepare_exit_indices_for_round(tier_idx)

                    if tier_idx in getattr(self, 'param_idxs', {}):
                        idx_map = self.param_idxs[tier_idx]
                        if 'conv1.weight' in idx_map:
                            c1_idx = idx_map['conv1.weight']
                            if c1_idx and len(c1_idx) > 0 and c1_idx[0] is not None:
                                logger.info(f"[BN]Tier {tier_idx}: param_idxs['conv1.weight'] out_idx len={len(c1_idx[0])}")
                            else:
                                logger.info(f"[BN]Tier {tier_idx}: param_idxs['conv1.weight'] has no out_idx")
                    else:
                        logger.warning(f"[BN]Tier {tier_idx}: NO param_idxs entry!")

                    snip_sd_new = snip_model.state_dict()
                    _loaded_from_full = 0
                    for k in snip_sd_new.keys():
                        if k.startswith('exit_heads.'):
                            continue
                        if k in full_sd and full_sd[k].shape == snip_sd_new[k].shape:
                            snip_sd_new[k] = full_sd[k].clone()
                            _loaded_from_full += 1
                    snip_model.load_state_dict(snip_sd_new, strict=False)
                    logger.info(f'[BN]Tier {tier_idx}: loaded {_loaded_from_full} keys from full_sd (correct SNIP positions)')

                    try:
                        from src.models.snip_utils import hard_prune_resnet as _hp_bn
                        _patch_bn = next(iter(loader))[0][:64] if loader else None
                        snip_model = _hp_bn(
                            snip_model, tier_mask,
                            patch_sample=_patch_bn,
                            patch_loader=loader,
                            width_scale=w_scale,
                        )
                        logger.info(f"[BN]Tier {tier_idx}: hard_prune done, "
                                   f"conv1={list(snip_model.conv1.weight.shape)}")
                    except Exception as hp_err:
                        logger.error(f"[BN]Tier {tier_idx}: hard_prune FAILED: {hp_err}")
                    loaded_sd = snip_model.state_dict()
                    if 'conv1.weight' in loaded_sd:
                        actual_conv1_shape = list(loaded_sd['conv1.weight'].shape)
                        model_conv1_out = snip_model.conv1.out_channels if hasattr(snip_model, 'conv1') else -1
                        logger.info(f"[BN]Tier {tier_idx}: AFTER load_state_dict, conv1.weight shape={actual_conv1_shape}")
                        logger.info(f"[BN]Tier {tier_idx}: snip_model.conv1.out_channels={model_conv1_out}")
                        if actual_conv1_shape[0] != model_conv1_out:
                            logger.error(f"[BN]CRITICAL MISMATCH: conv1.weight[0]={actual_conv1_shape[0]} != conv1.out_channels={model_conv1_out}")
                        if hasattr(snip_model, 'bn1'):
                            bn1_feat = snip_model.bn1.num_features
                            logger.info(f"[BN]Tier {tier_idx}: snip_model.bn1.num_features={bn1_feat}")
                            if actual_conv1_shape[0] != bn1_feat:
                                logger.error(f"[BN]MISMATCH: conv1.weight[0]={actual_conv1_shape[0]} != bn1.num_features={bn1_feat}")

                    for name, module in snip_model.named_modules():
                        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                            if name.startswith("exit_heads."):
                                continue
                            bn_features = module.num_features
                            weight_key = f"{name}.weight"
                            rm_key = f"{name}.running_mean"
                            if weight_key in loaded_sd:
                                loaded_shape = loaded_sd[weight_key].shape[0]
                                if loaded_shape != bn_features:
                                    logger.error(f"[BN]Tier {tier_idx}: BN MISMATCH {name}: loaded {weight_key}[0]={loaded_shape} != num_features={bn_features}")
                            if rm_key in loaded_sd:
                                rm_shape = loaded_sd[rm_key].shape[0]
                                if rm_shape != bn_features:
                                    logger.error(f"[BN]Tier {tier_idx}: BN running_mean MISMATCH {name}: {rm_shape} != num_features={bn_features}")

                    try:
                        snip_model.eval()
                        with torch.no_grad():
                            test_input = torch.randn(1, 3, 32, 32, device=dev)
                            _ = snip_model(test_input)
                        logger.info(f"[BN]Tier {tier_idx}: TEST FORWARD PASSED!")
                    except Exception as test_err:
                        logger.error(f"[BN]Tier {tier_idx}: TEST FORWARD FAILED: {test_err}")
                        try:
                            x = torch.randn(1, 3, 32, 32, device=dev)
                            x = snip_model.conv1(x)
                            logger.info(f"[BN]  After conv1: x.shape={list(x.shape)}")
                            x = snip_model.bn1(x)
                            logger.info(f"[BN]  After bn1: x.shape={list(x.shape)}")
                        except Exception as stem_err:
                            logger.error(f"[BN]  STEM FAILED: {stem_err}")
                            logger.error(f"[BN]  conv1.weight.shape={list(snip_model.conv1.weight.shape)}")
                            logger.error(f"[BN]  conv1.out_channels={snip_model.conv1.out_channels}")
                            logger.error(f"[BN]  bn1.num_features={snip_model.bn1.num_features}")
                            logger.error(f"[BN]  bn1.running_mean.shape={list(snip_model.bn1.running_mean.shape)}")
                        for s_idx, stage in enumerate(snip_model.layers):
                            for b_idx, block in enumerate(stage):
                                try:
                                    x_before = x.clone()
                                    x = block(x)
                                    logger.info(f"[BN]  After layers.{s_idx}.{b_idx}: x.shape={list(x.shape)}")
                                except Exception as blk_err:
                                    logger.error(f"[BN]  BLOCK layers.{s_idx}.{b_idx} FAILED: {blk_err}")
                                    logger.error(f"[BN]  Input shape was: {list(x_before.shape)}")
                                    logger.error(f"[BN]  conv1.weight.shape={list(block.conv1.weight.shape)}")
                                    logger.error(f"[BN]  bn1.num_features={block.bn1.num_features}, running_mean.shape={list(block.bn1.running_mean.shape)}")
                                    logger.error(f"[BN]  conv2.weight.shape={list(block.conv2.weight.shape)}")
                                    logger.error(f"[BN]  bn2.num_features={block.bn2.num_features}, running_mean.shape={list(block.bn2.running_mean.shape)}")
                                    if block.downsample is not None:
                                        logger.error(f"[BN]  downsample[0].weight.shape={list(block.downsample[0].weight.shape)}")
                                        logger.error(f"[BN]  downsample[1].num_features={block.downsample[1].num_features}")
                                    raise

                    self._bn_force_tracking(snip_model)
                    snip_model.eval()
                    _head_pref_snip = f"exit_heads.{tier_idx}."
                    for name, m in snip_model.named_modules():
                        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                            if name.startswith("exit_heads."):
                                if not (_tier_batchstat and name.startswith(_head_pref_snip)):
                                    continue
                                if getattr(m, "running_mean", None) is None:
                                    continue
                            m.train()
                            m.running_mean.zero_()
                            m.running_var.fill_(1.0)
                            if hasattr(m, "num_batches_tracked") and m.num_batches_tracked is not None:
                                m.num_batches_tracked.zero_()
                            m.momentum = None

                    with torch.no_grad():
                        pre_fwd_sd = snip_model.state_dict()
                        if 'conv1.weight' in pre_fwd_sd:
                            pre_fwd_shape = list(pre_fwd_sd['conv1.weight'].shape)
                            logger.info(f"[BN]Tier {tier_idx}: JUST BEFORE forward, conv1.weight shape={pre_fwd_shape}")

                        expected_channels = {
                            0: int(16 * w_scale),
                            1: int(32 * w_scale),
                            2: int(64 * w_scale),
                        }
                        mismatches_found = []
                        for name, mod in snip_model.named_modules():
                            if name.startswith("exit_heads."):
                                continue
                            if isinstance(mod, nn.Conv2d):
                                w_key = f"{name}.weight"
                                if w_key in pre_fwd_sd:
                                    loaded_out = pre_fwd_sd[w_key].shape[0]
                                    model_out = mod.out_channels
                                    if loaded_out != model_out:
                                        mismatches_found.append((name, "conv", loaded_out, model_out))
                            elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
                                w_key = f"{name}.weight"
                                if w_key in pre_fwd_sd:
                                    loaded_ch = pre_fwd_sd[w_key].shape[0]
                                    model_ch = mod.num_features
                                    if loaded_ch != model_ch:
                                        mismatches_found.append((name, "bn", loaded_ch, model_ch))

                        if mismatches_found:
                            logger.error(f"[BN]Tier {tier_idx}: FOUND {len(mismatches_found)} CRITICAL MISMATCHES!")
                            for name, typ, loaded, model in mismatches_found[:10]:
                                logger.error(f"[BN]  {name} ({typ}): loaded={loaded} vs model={model}")
                        else:
                            logger.info(f"[BN]Tier {tier_idx}: All conv/bn layers verified - no mismatches")

                        bn_fixes = 0
                        for name, m in snip_model.named_modules():
                            if not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                                continue
                            if name.startswith("exit_heads."):
                                continue
                            nf = m.num_features
                            if m.running_mean is not None and m.running_mean.shape[0] != nf:
                                old_shape = m.running_mean.shape[0]
                                m.running_mean = torch.zeros(nf, device=m.running_mean.device, dtype=m.running_mean.dtype)
                                logger.warning(f"[BN]FIX: {name}.running_mean {old_shape} -> {nf}")
                                bn_fixes += 1
                            if m.running_var is not None and m.running_var.shape[0] != nf:
                                old_shape = m.running_var.shape[0]
                                m.running_var = torch.ones(nf, device=m.running_var.device, dtype=m.running_var.dtype)
                                logger.warning(f"[BN]FIX: {name}.running_var {old_shape} -> {nf}")
                                bn_fixes += 1
                            if m.weight is not None and m.weight.shape[0] != nf:
                                old_shape = m.weight.shape[0]
                                m.weight = nn.Parameter(torch.ones(nf, device=m.weight.device, dtype=m.weight.dtype))
                                logger.warning(f"[BN]FIX: {name}.weight {old_shape} -> {nf}")
                                bn_fixes += 1
                            if m.bias is not None and m.bias.shape[0] != nf:
                                old_shape = m.bias.shape[0]
                                m.bias = nn.Parameter(torch.zeros(nf, device=m.bias.device, dtype=m.bias.dtype))
                                logger.warning(f"[BN]FIX: {name}.bias {old_shape} -> {nf}")
                                bn_fixes += 1
                        if bn_fixes > 0:
                            logger.warning(f"[BN]Applied {bn_fixes} BN shape fixes for Tier {tier_idx}")

                        logger.info(f"[BN]Tier {tier_idx}: Starting test forward...")
                        try:
                            test_x = torch.randn(2, 3, 32, 32, device=dev)
                            snip_model.eval()
                            with torch.no_grad():
                                _ = snip_model(test_x)
                            logger.info(f"[BN]Tier {tier_idx}: Test forward PASSED")
                        except Exception as test_e:
                            logger.error(f"[BN]Tier {tier_idx}: Test forward FAILED: {test_e}")
                            try:
                                x = test_x
                                x = snip_model.conv1(x)
                                logger.info(f"[BN]  conv1 output: {list(x.shape)}")
                                x = snip_model.bn1(x)
                                logger.info(f"[BN]  bn1 output: {list(x.shape)}")
                                x = snip_model.relu(x)
                                for s_idx, stage in enumerate(snip_model.layers):
                                    for b_idx, block in enumerate(stage):
                                        x_in = x
                                        try:
                                            x = block(x)
                                            logger.info(f"[BN]  layers.{s_idx}.{b_idx} output: {list(x.shape)}")
                                        except Exception as blk_e:
                                            logger.error(f"[BN]  layers.{s_idx}.{b_idx} FAILED: {blk_e}")
                                            logger.error(f"[BN]    Input shape: {list(x_in.shape)}")
                                            logger.error(f"[BN]    block.conv1.weight: {list(block.conv1.weight.shape)}")
                                            logger.error(f"[BN]    block.bn1.num_features: {block.bn1.num_features}")
                                            logger.error(f"[BN]    block.bn1.running_mean: {list(block.bn1.running_mean.shape)}")
                                            logger.error(f"[BN]    block.conv2.weight: {list(block.conv2.weight.shape)}")
                                            logger.error(f"[BN]    block.bn2.num_features: {block.bn2.num_features}")
                                            logger.error(f"[BN]    block.bn2.running_mean: {list(block.bn2.running_mean.shape)}")
                                            if block.downsample:
                                                logger.error(f"[BN]    downsample[0].weight: {list(block.downsample[0].weight.shape)}")
                                                logger.error(f"[BN]    downsample[1].num_features: {block.downsample[1].num_features}")
                                                logger.error(f"[BN]    downsample[1].running_mean: {list(block.downsample[1].running_mean.shape)}")
                                            raise
                            except Exception:
                                pass
                            raise test_e

                        for batch_idx, xb in enumerate(data_batches):
                            try:
                                _ = snip_model(xb.to(dev, non_blocking=True))
                            except Exception as e:
                                logger.warning(f"[BN]Tier {tier_idx}: Forward failed on batch {batch_idx}/{len(data_batches)}: {e}")
                                if batch_idx == 0:
                                    logger.warning(f"[SERVER][BN][SNIP] Forward failed for tier {tier_idx} on first batch: {e}")
                                    fail_sd = snip_model.state_dict()
                                    logger.warning(f"[BN]On forward failure:")
                                    if 'conv1.weight' in fail_sd:
                                        logger.warning(f"[BN]  conv1.weight shape={list(fail_sd['conv1.weight'].shape)}")
                                    if hasattr(snip_model, 'conv1'):
                                        logger.warning(f"[BN]  snip_model.conv1.in_channels={snip_model.conv1.in_channels}")
                                        logger.warning(f"[BN]  snip_model.conv1.out_channels={snip_model.conv1.out_channels}")
                                    if hasattr(snip_model, 'bn1'):
                                        logger.warning(f"[BN]  snip_model.bn1.num_features={snip_model.bn1.num_features}")
                                        logger.warning(f"[BN]  snip_model.bn1.running_mean shape={list(snip_model.bn1.running_mean.shape)}")

                                    logger.warning(f"[BN]Checking ALL BN layers for mismatches:")
                                    for name, module in snip_model.named_modules():
                                        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                                            if name.startswith("exit_heads."):
                                                continue
                                            weight_key = f"{name}.weight"
                                            if weight_key in fail_sd:
                                                loaded_ch = fail_sd[weight_key].shape[0]
                                                model_ch = module.num_features
                                                if loaded_ch != model_ch:
                                                    logger.error(f"[BN]  FOUND MISMATCH: {name} loaded={loaded_ch} model={model_ch}")
                                                    conv_name = name.replace('bn', 'conv').replace('.1.', '.0.').replace('.downsample.1', '.downsample.0')
                                                    conv_wkey = f"{conv_name}.weight"
                                                    if conv_wkey in fail_sd:
                                                        logger.error(f"[BN]  Corresponding conv: {conv_wkey} shape={list(fail_sd[conv_wkey].shape)}")
                                break

                    logger.info(f"[BN]Tier {tier_idx}: Batch loop completed, setting to eval mode")
                    snip_model.eval()

                    logger.info(f"[BN]Tier {tier_idx}: Starting scatter phase")
                    snip_final_sd = snip_model.state_dict()
                    idx_map = getattr(self, 'param_idxs', {}).get(tier_idx, {})

                    for k, v in snip_final_sd.items():
                        if not (k.endswith("running_mean") or k.endswith("running_var")):
                            continue
                        if k.startswith("exit_heads."):
                            continue

                        v_cpu = v.detach().cpu()
                        if k not in full_sd:
                            logger.debug(f"[BN]Tier {tier_idx}: key {k} not in full_sd, skipping")
                            continue
                        full_k_shape = full_sd[k].shape

                        if k not in bn_accum:
                            bn_accum[k] = {
                                'sum': torch.zeros(full_k_shape),
                                'weight': torch.zeros(full_k_shape),
                                'tier_vals': []
                            }

                        if bn_accum[k]['sum'].shape[0] < full_k_shape[0]:
                            old_shape = bn_accum[k]['sum'].shape[0]
                            logger.warning(f"[BN]Tier {tier_idx}: Expanding bn_accum[{k}] from {old_shape} to {full_k_shape[0]}")
                            new_sum = torch.zeros(full_k_shape)
                            new_sum[:old_shape] = bn_accum[k]['sum']
                            bn_accum[k]['sum'] = new_sum
                            new_wt = torch.zeros(full_k_shape)
                            new_wt[:old_shape] = bn_accum[k]['weight']
                            bn_accum[k]['weight'] = new_wt

                        out_idx = None
                        if k in idx_map:
                            idx_list = idx_map[k]
                            if idx_list and len(idx_list) > 0:
                                out_idx = idx_list[0] if idx_list[0] is not None else None
                            else:
                                logger.debug(f"[SERVER][BN]idx_map[{k}] is empty, using prefix fallback")

                        if out_idx is not None and len(out_idx) == v_cpu.numel():
                            for i, gi in enumerate(out_idx.long()):
                                if gi < bn_accum[k]['sum'].numel():
                                    bn_accum[k]['sum'][gi] += v_cpu[i] * tier_weight
                                    bn_accum[k]['weight'][gi] += tier_weight
                        else:
                            n_ch = min(v_cpu.shape[0], bn_accum[k]['sum'].shape[0])
                            bn_accum[k]['sum'][:n_ch] += v_cpu[:n_ch] * tier_weight
                            bn_accum[k]['weight'][:n_ch] += tier_weight

                        bn_accum[k]['tier_vals'].append((tier_idx, w_scale, v_cpu.mean().item()))
                        _cbe = self._calibrated_bn_by_exit.setdefault(tier_idx, {})
                        _buf = _cbe.get(k)
                        if _buf is None:
                            _buf = full_sd[k].detach().cpu().clone()
                        if out_idx is not None and len(out_idx) == v_cpu.numel():
                            _buf[out_idx.long()] = v_cpu
                        else:
                            _n = min(int(v_cpu.shape[0]), int(_buf.shape[0])); _buf[:_n] = v_cpu[:_n]
                        _cbe[k] = _buf

                    if _tier_batchstat:
                        _head_pref_snip = f"exit_heads.{tier_idx}."
                        _cbe = self._calibrated_bn_by_exit.setdefault(tier_idx, {})
                        _n_head = 0
                        for k, v in snip_final_sd.items():
                            if not (k.endswith("running_mean") or k.endswith("running_var")):
                                continue
                            if not k.startswith(_head_pref_snip):
                                continue
                            _cbe[k] = v.detach().cpu().clone()
                            _n_head += 1
                        logger.info(f"[BN][tier_batchstat] Tier {tier_idx}: stored {_n_head} "
                                    f"exit-head BN buffers (SNIP path)")

                    logger.info(f"[BN]Tier {tier_idx}: After scatter, bn_accum has {len(bn_accum)} entries")
                    if len(bn_accum) > 0:
                        sample_keys = list(bn_accum.keys())[:3]
                        for sk in sample_keys:
                            wt = bn_accum[sk]['weight']
                            wt_max = float(wt.max()) if hasattr(wt, 'max') else wt
                            wt_min = float(wt.min()) if hasattr(wt, 'min') else wt
                            logger.info(f"[BN]  {sk}: weight_range=({wt_min:.4f}, {wt_max:.4f}), sum_mean={bn_accum[sk]['sum'].mean().item():.4f}")
                    else:
                        bn_keys_in_sd = [k for k in snip_final_sd.keys() if (k.endswith("running_mean") or k.endswith("running_var")) and not k.startswith("exit_heads.")]
                        logger.warning(f"[BN]bn_accum is empty! snip_final_sd has {len(bn_keys_in_sd)} BN keys")
                        if bn_keys_in_sd:
                            logger.warning(f"[BN]  First 3 BN keys: {bn_keys_in_sd[:3]}")
                            for test_k in bn_keys_in_sd[:3]:
                                in_full = test_k in full_sd
                                logger.warning(f"[BN]  {test_k} in full_sd: {in_full}")

                    logger.info(f"[SERVER][BN]Tier {tier_idx} (SNIP, w={w_scale:.2f}) calibrated with {len(data_batches)} batches, weight={tier_weight:.3f}")

                    del snip_model
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    continue

                except Exception as e:
                    import traceback
                    logger.error(f"[SERVER][BN]SNIP BN calibration FAILED for tier {tier_idx}: {e}")
                    logger.error(f"[BN]TRACEBACK:\n{traceback.format_exc()}")
                    raise

            logger.info(f"[BN]Tier {tier_idx}: Entering NON-SNIP calibration path")
            self._bn_force_tracking(tier_shadow)
            tier_shadow.eval()

            _head_pref_ns = f"exit_heads.{tier_idx}."
            for name, m in tier_shadow.named_modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    if name.startswith("exit_heads."):
                        if not (_tier_batchstat and name.startswith(_head_pref_ns)):
                            continue
                        if getattr(m, "running_mean", None) is None:
                            continue
                    m.train()
                    m.running_mean.zero_()
                    m.running_var.fill_(1.0)
                    if hasattr(m, "num_batches_tracked") and m.num_batches_tracked is not None:
                        m.num_batches_tracked.zero_()
                    m.momentum = None

            with torch.no_grad():
                for xb in data_batches:
                    try:
                        _ = tier_shadow(xb.to(dev, non_blocking=True))
                    except Exception as e:
                        logger.debug(f"[SERVER][BN] Forward failed for tier {tier_idx}: {e}")
                        break

            tier_shadow.eval()

            tier_final_sd = tier_shadow.state_dict()
            for k, v in tier_final_sd.items():
                if not (k.endswith("running_mean") or k.endswith("running_var")):
                    continue
                if k.startswith("exit_heads."):
                    continue

                v_cpu = v.detach().cpu()

                if k not in full_sd:
                    logger.debug(f"[BN]Tier {tier_idx}: key {k} not in full_sd, skipping (non-SNIP path)")
                    continue
                full_k_shape = full_sd[k].shape

                if k not in bn_accum:
                    bn_accum[k] = {
                        'sum': torch.zeros(full_k_shape),
                        'weight': torch.zeros(full_k_shape),
                        'tier_vals': []
                    }

                if bn_accum[k]['sum'].shape[0] < full_k_shape[0]:
                    old_shape = bn_accum[k]['sum'].shape[0]
                    logger.warning(f"[BN]Tier {tier_idx}: Expanding bn_accum[{k}] from {old_shape} to {full_k_shape[0]} (non-SNIP path)")
                    new_sum = torch.zeros(full_k_shape)
                    new_sum[:old_shape] = bn_accum[k]['sum']
                    bn_accum[k]['sum'] = new_sum
                    if hasattr(bn_accum[k]['weight'], 'shape'):
                        new_wt = torch.zeros(full_k_shape)
                        new_wt[:old_shape] = bn_accum[k]['weight']
                        bn_accum[k]['weight'] = new_wt

                n_ch = min(v_cpu.shape[0], bn_accum[k]['sum'].shape[0])
                bn_accum[k]['sum'][:n_ch] += v_cpu[:n_ch] * tier_weight
                bn_accum[k]['weight'][:n_ch] += tier_weight
                bn_accum[k]['tier_vals'].append((tier_idx, w_scale, v_cpu[:n_ch].mean().item()))
                _cbe = self._calibrated_bn_by_exit.setdefault(tier_idx, {})
                _buf = _cbe.get(k)
                if _buf is None:
                    _buf = full_sd[k].detach().cpu().clone()
                _nn = min(int(v_cpu.shape[0]), int(_buf.shape[0])); _buf[:_nn] = v_cpu[:_nn]
                _cbe[k] = _buf

            if _tier_batchstat:
                _head_pref_ns = f"exit_heads.{tier_idx}."
                _cbe = self._calibrated_bn_by_exit.setdefault(tier_idx, {})
                _n_head = 0
                for k, v in tier_final_sd.items():
                    if not (k.endswith("running_mean") or k.endswith("running_var")):
                        continue
                    if not k.startswith(_head_pref_ns):
                        continue
                    _cbe[k] = v.detach().cpu().clone()
                    _n_head += 1
                logger.info(f"[BN][tier_batchstat] Tier {tier_idx}: stored {_n_head} "
                            f"exit-head BN buffers (non-SNIP path)")

            del tier_shadow
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

            logger.info(f"[BN]Tier {tier_idx} (non-SNIP, w={w_scale:.2f}): After accumulation, bn_accum has {len(bn_accum)} entries, weight={tier_weight:.3f}")

        logger.info(f"[BN]=== FINALIZATION: bn_accum has {len(bn_accum)} entries ===")
        if len(bn_accum) > 0:
            sample_keys = list(bn_accum.keys())[:3]
            for sk in sample_keys:
                wt = bn_accum[sk]['weight']
                wt_max = float(wt.max()) if hasattr(wt, 'max') else wt
                wt_min = float(wt.min()) if hasattr(wt, 'min') else wt
                logger.info(f"[BN]  {sk}: weight_range=({wt_min:.4f}, {wt_max:.4f})")

        final_sd = full_sd.copy()
        for k, acc in bn_accum.items():
            wt = acc['weight']
            if hasattr(wt, 'max') and wt.max() > 1e-6:
                mask = wt > 1e-6
                result = acc['sum'].clone()
                result[mask] = acc['sum'][mask] / wt[mask]
                final_sd[k] = result
            elif not hasattr(wt, 'max') and wt > 1e-6:
                final_sd[k] = acc['sum'] / wt

        if self._calibrated_bn_by_exit:
            _deep = max(self._calibrated_bn_by_exit.keys())
            for _k, _buf in self._calibrated_bn_by_exit[_deep].items():
                if _k in final_sd:
                    final_sd[_k] = _buf.clone()

        self._calibrated_bn_buffers = {k: final_sd[k].clone() for k in bn_keys_in_full_sd if k in final_sd}
        logger.info(f"[BN]Cached {len(self._calibrated_bn_buffers)} calibrated BN buffers")

        if original_keys is None or len(original_keys) != payload_len:
            logger.warning(f"[BN]original_keys mismatch, falling back to filtered keys")
            original_keys = [k for k in full_keys if not ('running' in k or 'num_batches' in k)][:payload_len]

        full_out = [final_sd[k].detach().cpu().numpy() for k in original_keys]
        new_params = weights_to_parameters(full_out)

        logger.info(f"[SERVER][BN] Per-tier calibration complete: {len(bn_accum)} BN buffers updated, returning {len(original_keys)} keys")

        del full_shadow
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        return new_params

    def _mask_sig(self, d: dict) -> str:
        import json, hashlib
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def _exit_is_snip(self, exit_i: int) -> bool:
        try:
            pm = getattr(self.ckp.config.app.args, "pruning_mode", [])
            return (exit_i < len(pm)) and (str(pm[exit_i]).lower() in ("snip", "synflow"))
        except Exception:
            return False

    def _mask_for_exit(self, exit_i: int):
        try:
            width = float(self.width_scaling[exit_i])
        except Exception:
            width = 1.0
        return self._mask_for_width(width)

    def _mask_for_width(self, width: float):
        m = self._snip_mask_by_width.get(float(width), None)
        if isinstance(m, dict) and m:
            return m

        try:
            if hasattr(self.app, "width_shape"):
                shape = self.app.width_shape(width) or {}
                m = shape.get("snip_mask", None)
                if isinstance(m, dict) and m:
                    self._snip_mask_by_width[float(width)] = m
                    return m
        except Exception:
            pass

        try:
            if hasattr(self.app, "exit_shape") and hasattr(self, "width_scaling"):
                for e in range(self.no_of_exits):
                    if float(self.width_scaling[e]) == float(width):
                        shape = self.app.exit_shape(e) or {}
                        m = shape.get("snip_mask", None)
                        if isinstance(m, dict) and m:
                            self._snip_mask_by_width[float(width)] = m
                            return m
        except Exception:
            pass

        return None

    def _mark_bn_recal_clients(self, before_map: dict, after_map: dict, rnd: int) -> None:
        changed = set()
        if self.bn_on_regroup and before_map and after_map:
            for cid, new_exit in after_map.items():
                old_exit = before_map.get(cid, None)
                if old_exit is not None and int(old_exit) != int(new_exit):
                    changed.add(cid)

        if changed:
            self._bn_recal_next.update(changed)
            logger.info("[SERVER][BN] round %d -> exit changes for %d clients; scheduling BN recal next round", rnd, len(changed))

    def _compute_owen_slice_weights(
        self,
        results,
        *,
        per_exit_norm: bool = True,
        temp: float = 0.35,
        floor: float = 0.50,
        ceil: float = 2.00,
    ) -> Dict[str, float]:
        import numpy as np

        cids  = [c.cid for (c, _) in results]
        exits = np.array([int(getattr(self, "clients_exit", {}).get(cid, 0)) for cid in cids], dtype=int)
        vals  = np.array([float(max(1e-8, getattr(c, "value", 1.0))) for (c, _) in results], dtype=float)

        z = np.log(vals + 1e-12)

        def _softmax(x, t):
            x = x - x.max()
            y = np.exp(x / max(1e-6, t))
            s = y.sum()
            return y / s if s > 0 else np.ones_like(y) / len(y)

        w = np.zeros_like(z)

        if per_exit_norm:
            for e in np.unique(exits):
                idx = np.where(exits == e)[0]
                if idx.size == 0:
                    continue
                w_e = _softmax(z[idx], temp) * float(idx.size)
                w_e = np.clip(w_e, floor, ceil)
                w_e *= (idx.size / w_e.sum())
                w[idx] = w_e
        else:
            w = _softmax(z, temp) * float(len(z))
            w = np.clip(w, floor, ceil)
            w *= (len(w) / w.sum())

        return {cid: float(wi) for cid, wi in zip(cids, w)}

    def _owen_mix_factor(self, rnd: int, total_rounds: Optional[int] = None, mode: str = "linear_up") -> float:
        if total_rounds is None:
            try:
                total_rounds = int(getattr(self, "global_rounds", 200))
            except Exception:
                total_rounds = 200
        r = max(0, min(rnd, max(1, total_rounds)))
        if mode == "const":
            return float(getattr(self, "owen_mix_const", 1.0))
        if mode == "linear_up":
            return float(r / float(max(1, total_rounds)))
        if mode == "linear_down":
            return float(1.0 - r / float(max(1, total_rounds)))
        return 1.0

    def _owen_value_for(self, cid: str, neutral: float = 1.0) -> float:
        try:
            m = getattr(self, "_owen_values", None)
            if isinstance(m, dict) and cid in m:
                v = float(m[cid])
                if v > 0 and np.isfinite(v):
                    return v
        except Exception:
            pass
        try:
            mgr = self.client_manager()
            for p in getattr(mgr, "all")() if callable(getattr(mgr, "all", None)) else []:
                if getattr(p, "cid", None) == cid:
                    return float(getattr(p, "value", neutral))
        except Exception:
            pass
        return float(neutral)

    def owen_runtime_update(self, **kwargs):
        try:
            cv = getattr(self, "client_valuation", None)
            if cv is not None and hasattr(cv, "update_from_server"):
                cv.update_from_server(**kwargs)
        except Exception:
            pass

    def owen_freeze(self, value=None):
        try:
            cv = getattr(self, "client_valuation", None)
            if cv is not None and hasattr(cv, "freeze_values"):
                cv.freeze_values(server=self._server if hasattr(self, "_server") else self, value=value)
        except Exception:
            pass

    def _owen_update(self, rnd: int, server=None):
        if not bool(getattr(self, "owen_enabled", True)):
            return
        if not hasattr(self, "client_valuation") or self.client_valuation is None:
            return
        cv = self.client_valuation
        try:
            _cli_sched = {
                "temp0": float(getattr(cv, "temp0", float("nan"))),
                "temp1": float(getattr(cv, "temp1", float("nan"))),
                "gamma": float(getattr(cv, "gamma", float("nan"))),
                "lam": float(getattr(cv, "lam", float("nan"))),
                "ema": float(getattr(cv, "ema_decay", float("nan"))),
            }
        except Exception:
            _cli_sched = {}
        try:
            total = int(getattr(server.ckp.config.app.args, "global_rounds", 200))
        except Exception:
            total = 200
        prog = max(0.0, min(1.0, rnd / max(1, total)))

        _honor_cli = __import__("os").environ.get("SNOWFL_OWEN_HONOR_CLI_REGROUP", "0") == "1"
        if getattr(self, "runtime_owen_schedule", False) and not _honor_cli:
            cv.lam = max(0.02, 0.35 * (1.0 - prog))
            cv.lam_schedule = "off"
            cv.gamma = min(1.0, 0.90 * (0.25 + 0.75 * prog))
            cv.gamma_schedule = "off"
            cv.temp0, cv.temp1 = 0.50, 0.08
            cv.beta0, cv.beta1 = 1.00, 1.15
            cv.normalize_round = False
            cv.stale_half_life = 6

        if getattr(self, "runtime_owen_schedule", False):
            if not _honor_cli:
                cv.intra_mix_eps        = 0.03
                cv.strict_equal_groups  = True
                cv.map_best_to_deepest  = True
                cv.use_target_in_shapley = True
                cv.aggressive_mode      = (prog <= 0.20)
            cv.regroup_every        = int(getattr(cv, "regroup_every", 10))
            cv.min_stay_rounds      = int(getattr(cv, "min_stay_rounds", 10))
            cv.ema_decay            = max(0.5, float(getattr(cv, "ema_decay", 0.85) or 0.0))
            cv.idle_ema             = float(getattr(cv, "idle_ema", 0.0) or 0.0)

        try:
            _clob = bool(getattr(self, "runtime_owen_schedule", True))
            logger.info(
                f"[OWEN-SCHED][rnd {rnd}] runtime_owen_schedule={_clob} prog={prog:.3f} "
                f"temp0={float(getattr(cv,'temp0',float('nan'))):.4g}(cli={_cli_sched.get('temp0',float('nan')):.4g}) "
                f"temp1={float(getattr(cv,'temp1',float('nan'))):.4g}(cli={_cli_sched.get('temp1',float('nan')):.4g}) "
                f"gamma={float(getattr(cv,'gamma',float('nan'))):.4g}(cli={_cli_sched.get('gamma',float('nan')):.4g}) "
                f"lam={float(getattr(cv,'lam',float('nan'))):.4g}(cli={_cli_sched.get('lam',float('nan')):.4g}) "
                f"ema={float(getattr(cv,'ema_decay',float('nan'))):.4g}(cli={_cli_sched.get('ema',float('nan')):.4g}) "
                f"clobbered={'YES' if _clob else 'no'}"
            )
        except Exception:
            pass

    def _log_mem_probe(self, rnd):
        import os as _os
        parts = [f"[MEMPROBE] rnd={rnd}"]
        try:
            import psutil
            _p = psutil.Process()
            _self_rss = _p.memory_info().rss
            _kids = _p.children(recursive=True)
            _kids_rss = sum((c.memory_info().rss for c in _kids), 0)
            parts.append(f"driver_rss={_self_rss/1e9:.2f}G workers={len(_kids)} "
                         f"workers_rss={_kids_rss/1e9:.2f}G total_rss={(_self_rss+_kids_rss)/1e9:.2f}G")
        except Exception as e:
            parts.append(f"psutil_na({e})")
        try:
            _st = _os.statvfs("/dev/shm")
            _shm_used = (_st.f_blocks - _st.f_bfree) * _st.f_frsize
            parts.append(f"devshm_used={_shm_used/1e9:.2f}G")
        except Exception:
            pass
        try:
            import torch as _t
            if _t.cuda.is_available():
                parts.append(f"cuda_alloc={_t.cuda.memory_allocated()/1e9:.2f}G "
                             f"cuda_resv={_t.cuda.memory_reserved()/1e9:.2f}G")
        except Exception:
            pass
        try:
            import tracemalloc as _tm
            if _tm.is_tracing():
                _cur, _peak = _tm.get_traced_memory()
                parts.append(f"pyheap_cur={_cur/1e9:.2f}G pyheap_peak={_peak/1e9:.2f}G")
        except Exception:
            pass
        logger.info(" ".join(parts))

    def _apply_owen_shrink(self, new_params, rnd: int):
        s = float(getattr(self, "owen_shrink", 1.0))
        if abs(s - 1.0) < 1e-12 or new_params is None:
            return new_params
        prev = getattr(self, "_owen_shrink_prev_params", None)
        if prev is None:
            self._owen_shrink_prev_params = new_params
            return new_params
        try:
            _prev = parameters_to_weights(prev)
            _agg  = parameters_to_weights(new_params)
            if len(_prev) != len(_agg):
                self._owen_shrink_prev_params = new_params
                return new_params
            _out = []
            _nb = 0
            for _p, _a in zip(_prev, _agg):
                _pa = np.asarray(_p)
                _aa = np.asarray(_a)
                if (np.issubdtype(_aa.dtype, np.floating)
                        and tuple(_pa.shape) == tuple(_aa.shape)):
                    _blend = (_pa.astype(np.float32)
                              + s * (_aa.astype(np.float32) - _pa.astype(np.float32)))
                    _out.append(_blend.astype(_aa.dtype))
                    _nb += 1
                else:
                    _out.append(_aa)
            shrunk = weights_to_parameters(_out)
            self._owen_shrink_prev_params = shrunk
            if rnd <= 5 or rnd % 25 == 0:
                logger.info(f"[owen_shrink] rnd={rnd}: s={s:.3f} blended {_nb} tensors "
                            f"(g_new = g_prev + s*(g_agg - g_prev))")
            return shrunk
        except Exception as _e:
            logger.warning(f"[owen_shrink] rnd={rnd}: shrink skipped: {_e}")
            self._owen_shrink_prev_params = new_params
            return new_params

    def _log_config_banner(self, rnd):
        if getattr(self, "_config_banner_logged", False):
            return
        self._config_banner_logged = True
        import os as _os
        def _flag(name, default):
            return _os.environ.get(name, default)
        try:
            _args = getattr(getattr(self, "ckp", None) and self.ckp.config.app, "args", None)
            static_bn = True if _args is None else bool(getattr(_args, "static_bn", True))
        except Exception:
            static_bn = None
        try:
            cv = getattr(self, "client_valuation", None) or getattr(self, "_client_valuation", None)
            use_target = None if cv is None else bool(getattr(cv, "use_target_in_shapley", True))
        except Exception:
            use_target = None
        snip_norm = _flag("SNOWFL_SNIP_BUDGET_NORM", "1")
        floor     = float(getattr(self, "per_exit_floor_scale", 0.0))
        clobber   = bool(getattr(self, "runtime_owen_schedule", True))
        honor_cli = _flag("SNOWFL_OWEN_HONOR_CLI_REGROUP", "0")
        def _ok(cond): return "OK  " if cond else "WARN"
        lines = [
            "==================== [SNOWFL-CONFIG BANNER rnd %d] ====================" % rnd,
            "  SNIP  BUDGET=%s SALIENCY=%s BUDGET_NORM=%s [%s] WARMUP=%s MINFRAC=%s" % (
                _flag("SNOWFL_SNIP_BUDGET", "global"), _flag("SNOWFL_SNIP_SALIENCY", "taylor_bn"),
                snip_norm, _ok(snip_norm == "0"), _flag("SNOWFL_SNIP_WARMUP", "10"),
                _flag("SNOWFL_SNIP_BUDGET_MINFRAC", "0.30")),
            "  OWEN  per_exit_floor_scale=%.3g [%s] runtime_owen_schedule=%s owen_decouple_schedule=%s "
            "HONOR_CLI_REGROUP=%s owen_agg_warmup=%s use_target_in_shapley=%s [%s]" % (
                floor, _ok(floor == 0.0), clobber, bool(getattr(self, "owen_decouple_schedule", False)),
                honor_cli, getattr(self, "owen_agg_warmup", "?"), use_target,
                _ok(use_target is not False)),
            "  BN    static_bn=%s [%s] bn_sync_every=%s bn_calib_source=%s" % (
                static_bn, _ok(static_bn is not False), getattr(self, "bn_sync_every", "?"),
                getattr(self, "bn_calib_source", "?")),
            "  Canonical (BUG_REGISTRY): SNIP{NORM=0,SALIENCY=taylor_bn,WARMUP=10} "
            "OWEN{floor=0.0,use_target=True,schedule-not-clobbering} BN{static_bn=True}",
            "======================================================================",
        ]
        for _l in lines:
            logger.info("[SNOWFL-CONFIG] %s", _l)
        _alarms = []
        if floor > 0.0:
            _alarms.append("per_exit_floor_scale=%.3g (>0 renormalizes Owen to ~uniform=FedAvg; set 0.0)" % floor)
        if use_target is False:
            _alarms.append("use_target_in_shapley=False (valuation self-references; set True)")
        if _alarms:
            logger.warning("[SNOWFL-CONFIG][DRIFT-ALARM] %d known-buggy flag(s) ACTIVE this run: %s",
                           len(_alarms), " | ".join(_alarms))

    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
        current_parameters: Parameters,
        server=None,
    ):
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        try:
            self._log_config_banner(rnd)
        except Exception as _e:
            logger.warning("[SNOWFL-CONFIG] banner failed: %s", _e)

        import os as _os_mp, gc as _gc_mp
        try:
            _gc_mp.collect()
            import torch as _t_mp
            if _t_mp.cuda.is_available():
                _t_mp.cuda.empty_cache()
        except Exception:
            pass
        if _os_mp.environ.get("SNOWFL_MEMPROBE", "0") != "0":
            try:
                _ev = int(_os_mp.environ.get("SNOWFL_MEMPROBE_EVERY", "10") or 10)
            except Exception:
                _ev = 10
            if _ev > 0 and (rnd % _ev == 0 or rnd <= 3):
                self._log_mem_probe(rnd)

        _bf = float(getattr(self, "byzantine_frac", 0.0))
        if _bf > 0.0 and results:
            _k = max(1, int(np.ceil(_bf * len(results))))
            _rng = np.random.default_rng(int(rnd))
            for _i in range(min(_k, len(results))):
                try:
                    _w = parameters_to_weights(results[_i][1].parameters)
                    _w = [a + _rng.normal(0.0, 10.0, size=a.shape).astype(a.dtype) for a in _w]
                    results[_i][1].parameters = weights_to_parameters(_w)
                except Exception:
                    pass
            logger.info(f"[BYZANTINE] rnd={rnd} corrupted {min(_k,len(results))}/{len(results)} client updates (frac={_bf})")

        before_map = dict(getattr(self, "clients_exit", {}))

        has_owen = (hasattr(self, "client_valuation") and self.client_valuation is not None
                    and bool(getattr(self, "owen_enabled", True)))
        owen_active = has_owen and (bool(getattr(self, "runtime_owen_schedule", True))
                                    or bool(getattr(self, "owen_decouple_schedule", False)))

        uses_snip = getattr(self, "_snip_any", False)

        if not owen_active and not uses_snip:
            logger.info(f"[SNOWFL][AGG] rnd={rnd} Owen inactive (runtime_owen_schedule={getattr(self,'runtime_owen_schedule',True)}) / no SNIP -> ScaleFL aggregation")
            result = super().aggregate_fit(rnd, results, failures, current_parameters, server)

            try:
                after_map = dict(getattr(self, "clients_exit", {}))
                self._mark_bn_recal_clients(before_map, after_map, rnd)
            except Exception:
                pass

            if result[0] is not None:
                try:
                    if (self.bn_sync_every > 0 and rnd % self.bn_sync_every == 0):
                        self._current_round = rnd
                        result = (self._server_bn_recal_apply(result[0]), result[1])
                        if result and result[0] is not None:
                            self._last_global_params = result[0]
                except Exception as e:
                    import os as _os
                    _args = getattr(self.ckp.config.app, "args", None)
                    static_bn = True if _args is None else bool(getattr(_args, "static_bn", True))
                    if (not static_bn) and _os.environ.get('SNOWFL_BN_SERVER_RECAL', '') == '1':
                        raise
                    logger.warning("[SERVER][BN] Shadow BN recal skipped: %s", e)

            return result

        if hasattr(self, "_owen_update"):
            self._owen_update(rnd, server)

        owen_values = {}
        if has_owen:
            try:
                current_w  = parameters_to_weights(current_parameters)
                clients_w  = [parameters_to_weights(fr.parameters) for _, fr in results]
                client_n   = [float(getattr(fr, "num_examples", 1.0)) for _, fr in results]
                client_ids = [c.cid for (c, _) in results]
                lr = self.on_fit_config_fn(rnd).get("lr", 0.01) if self.on_fit_config_fn else 0.01

                import time as _time
                _t_owen = _time.perf_counter()
                _ = self.client_valuation.evaluate(
                    current_weights=current_w, lr=lr,
                    weights_1=clients_w, weights_2=None,
                    use_val=False, client_samples=client_n, client_ids=client_ids,
                    server=server, strategy=self, results=results, round_idx=rnd,
                )
                logger.info(f"[TIMING] rnd={rnd} owen_eval_s={_time.perf_counter()-_t_owen:.4f} "
                            f"n_clients={len(results)} n_perm={getattr(self.client_valuation,'n_perm','NA')}")
                owen_values = dict(getattr(self, "_owen_values", {}))
            except Exception as e:
                logger.warning(f"[SNOWFL] Owen valuation skipped: {e}")

        def _is_bn_buffer(name: str) -> bool:
            return name.endswith("running_mean") or name.endswith("running_var") or name.endswith("num_batches_tracked")

        full_params = self._ensure_full_global()
        full_list  = parameters_to_weights(full_params)
        full_sd    = {k: torch.from_numpy(v).cpu() for k, v in zip(self._all_full_keys, full_list)}

        acc   = {k: torch.zeros_like(v, dtype=(v.dtype if v.is_floating_point() else torch.float32)) for k, v in full_sd.items()}
        count = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in full_sd.items()}

        owen_agg_warmup = int(getattr(self, "owen_agg_warmup", 5))
        use_owen_in_agg = bool(owen_values) and len(owen_values) > 0 and rnd >= owen_agg_warmup

        if use_owen_in_agg:
            logger.info(f"[SNOWFL][AGG] rnd={rnd}: Using Owen-weighted aggregation (past warmup={owen_agg_warmup})")
        elif owen_values:
            logger.info(f"[SNOWFL][AGG] rnd={rnd}: Owen computed but NOT used in agg (warmup period, rnd < {owen_agg_warmup})")

        combined_weights = {}
        total_weight = 0.0
        _client_exit_map = {}

        _agg_mode = str(getattr(self, "owen_agg_mode", "clip")).lower()

        _aggowen_vi = []

        if use_owen_in_agg and _agg_mode in ("softmax_robust", "rank"):
            cids_l = [c.cid for (c, _) in results]
            vals = np.array([float(owen_values.get(c.cid, 1.0)) for (c, _) in results], dtype=float)
            n_arr = np.array([float(getattr(fr, "num_examples", 1.0)) for (_, fr) in results], dtype=float)

            tau = max(0.1, float(getattr(self, "owen_agg_tau", 1.0)))
            _flat = bool(np.ptp(vals) <= 1e-9)
            if _flat:
                z = np.zeros(len(vals), dtype=float)
            elif _agg_mode == "rank":
                ranks = np.argsort(np.argsort(vals)).astype(float) + 1.0
                z = (ranks - (len(vals) + 1) / 2.0) / max(1.0, len(vals))
            else:
                med = np.median(vals)
                mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-6
                z = np.clip((vals - med) / mad, -3.0, 3.0)

            zt = z / tau
            zt = zt - zt.max()
            w_owen = np.exp(zt)
            w_owen = w_owen / max(1e-12, w_owen.sum())

            w_uni = n_arr / max(1e-12, n_arr.sum())

            T_warm = max(1, int(getattr(self, "owen_agg_ramp_rounds", 50)))
            if rnd <= 0:
                lam = 0.0
            elif rnd >= T_warm:
                lam = 1.0
            else:
                lam = 0.5 * (1.0 - np.cos(np.pi * rnd / T_warm))
            w_mix = (1.0 - lam) * w_uni + lam * w_owen

            total_n = float(n_arr.sum())
            _train_lids = getattr(self, "_current_round_train_lids", {}) or {}
            for i, (client, fit_res) in enumerate(results):
                beta_i = max(1e-8, float(w_mix[i] * total_n))
                combined_weights[client.cid] = beta_i
                total_weight += beta_i
                _client_exit_map[client.cid] = _train_lids.get(
                    client.cid, before_map.get(client.cid, self.clients_exit.get(client.cid, 0))
                )

            logger.info(
                f"[rnd {rnd}][AGG] mode={_agg_mode} tau={tau:.2f} lam={lam:.3f} "
                f"w_owen: mean={w_owen.mean():.4f} std={w_owen.std():.4f} max/min_ratio={w_owen.max()/(w_owen.min()+1e-12):.2f}"
                + (" TIE-GUARD(flat vals -> uniform)" if _flat else "")
            )
        else:
            _amp = float(getattr(self, "owen_value_amplify", 1.0))
            _owen_mean = 1.0
            if use_owen_in_agg and getattr(self, "owen_recenter_mean", True) and owen_values:
                _vals = [float(owen_values[c.cid]) for c, _r in results
                         if c.cid in owen_values and float(owen_values[c.cid]) > 0.0]
                if _vals:
                    _mm = sum(_vals) / len(_vals)
                    if _mm > 1e-9:
                        _owen_mean = _mm
            _aggowen_vi = []
            results = sorted(results, key=lambda cr: str(getattr(cr[0], 'cid', '')).rjust(12, '0'))
            for client, fit_res in results:
                n_i = float(getattr(fit_res, "num_examples", 1.0))
                if use_owen_in_agg:
                    if client.cid in owen_values:
                        v_i = float(owen_values[client.cid]) / _owen_mean
                    else:
                        v_i = 1.0
                    if _amp != 1.0 and v_i > 0:
                        v_i = float(v_i ** _amp)
                    _floor = float(getattr(self, "owen_clip_floor", 0.5))
                    _ceil  = float(getattr(self, "owen_clip_ceil",  2.0))
                    v_i = max(_floor, min(_ceil, v_i))
                else:
                    v_i = 1.0
                _aggowen_vi.append(v_i)
                beta_i = max(1e-8, v_i * n_i)
                combined_weights[client.cid] = beta_i
                total_weight += beta_i
                _train_lids = getattr(self, "_current_round_train_lids", {}) or {}
                _client_exit_map[client.cid] = _train_lids.get(
                    client.cid, before_map.get(client.cid, self.clients_exit.get(client.cid, 0))
                )

        try:
            if _aggowen_vi:
                import numpy as _np_agg
                _va = _np_agg.asarray(_aggowen_vi, dtype=float)
                _floor_a = float(getattr(self, "owen_clip_floor", 0.5))
                _ceil_a = float(getattr(self, "owen_clip_ceil", 2.0))
                _n_floor = int((_va <= _floor_a + 1e-9).sum())
                _n_ceil = int((_va >= _ceil_a - 1e-9).sum())
                logger.info(
                    f"[AGG-OWEN][rnd {rnd}] use_owen_in_agg={use_owen_in_agg} n={_va.size} "
                    f"v_i[min={_va.min():.4f} p50={_np_agg.median(_va):.4f} max={_va.max():.4f}] "
                    f"pinned_floor({_floor_a:.3g})={_n_floor} pinned_ceil({_ceil_a:.3g})={_n_ceil}"
                )
        except Exception:
            pass

        _exit_groups = {}
        for cid, lid in _client_exit_map.items():
            _exit_groups.setdefault(lid, []).append(cid)

        n_active_exits = len(_exit_groups)
        if use_owen_in_agg and n_active_exits > 1 and total_weight > 0:
            for cid in combined_weights:
                combined_weights[cid] /= total_weight

            _floor_scale = float(getattr(self, "per_exit_floor_scale", 0.5))
            min_share = _floor_scale / max(1, n_active_exits) if _floor_scale > 0 else 0.0
            exit_totals = {lid: sum(combined_weights[c] for c in cids)
                           for lid, cids in _exit_groups.items()}
            floored = {lid: max(min_share, exit_totals[lid]) for lid in exit_totals}
            floored_sum = sum(floored.values())
            if floored_sum > 1e-12:
                floored = {lid: v / floored_sum for lid, v in floored.items()}
            for lid, cids in _exit_groups.items():
                target = floored[lid]
                cur = exit_totals[lid]
                if cur > 1e-12:
                    scale = target / cur
                    for c in cids:
                        combined_weights[c] *= scale
                elif cids:
                    equal = target / len(cids)
                    for c in cids:
                        combined_weights[c] = equal

            if rnd <= 5 or rnd % 25 == 0:
                _exit_summary = {lid: (len(cids), round(sum(combined_weights[c] for c in cids), 4))
                                for lid, cids in _exit_groups.items()}
                logger.info(f"[AGG] rnd={rnd}: Per-exit floor (now exact): {_exit_summary} (min_share={min_share:.3f})")
        elif total_weight > 0:
            for cid in combined_weights:
                combined_weights[cid] /= total_weight

        used_prefix = 0

        import os as _os_del
        _v113_on = (_os_del.environ.get("SNOWFL_DELEGATE_AGG", "1") == "1"
                    and bool(getattr(self, "_inclusive_mode", True)))
        if _v113_on:
            _saved_ne = {}
            for _cl, _fr in results:
                _saved_ne[_cl.cid] = getattr(_fr, "num_examples", 1.0)
                _bw = combined_weights.get(_cl.cid, None)
                if _bw is not None and float(_bw) > 0:
                    try: _fr.num_examples = float(_bw)
                    except Exception: pass
            try:
                _result = super().aggregate_fit(rnd, results, failures, current_parameters, server)
            finally:
                for _cl, _fr in results:
                    if _cl.cid in _saved_ne:
                        try: _fr.num_examples = _saved_ne[_cl.cid]
                        except Exception: pass
            if _result and _result[0] is not None:
                self._last_global_params = _result[0]
            try:
                self._mark_bn_recal_clients(before_map, dict(getattr(self, "clients_exit", {})), rnd)
            except Exception:
                pass
            if _result and _result[0] is not None and self.bn_sync_every > 0 and rnd % self.bn_sync_every == 0:
                try:
                    self._current_round = rnd
                    _result = (self._server_bn_recal_apply(_result[0]), _result[1])
                    if _result and _result[0] is not None:
                        self._last_global_params = _result[0]
                except Exception as _e:
                    import os as _os
                    _args = getattr(self.ckp.config.app, "args", None)
                    static_bn = True if _args is None else bool(getattr(_args, "static_bn", True))
                    if (not static_bn) and _os.environ.get('SNOWFL_BN_SERVER_RECAL', '') == '1':
                        raise
                    logger.warning(f"[SERVER][BN]recal skipped: {_e}")
            logger.info(f"[SNOWFL][AGG]rnd={rnd}: delegated SNIP aggregation to ScaleFL "
                        f"super() with Owen weights (n_clients={len(results)})")
            if _result and _result[0] is not None:
                _shrunk = self._apply_owen_shrink(_result[0], rnd)
                if _shrunk is not None and _shrunk is not _result[0]:
                    self._last_global_params = _shrunk
                    _result = (_shrunk, _result[1])
            return _result

        _snip_excl_out = {}
        _snip_excl_in  = {}
        if getattr(self, '_snip_any', False) and hasattr(self, '_exit_index_map'):
            for _se in range(len(self.pruning_mode)):
                if str(self.pruning_mode[_se]).lower() != 'snip':
                    continue
                for _sk, _sv in self._exit_index_map.get(_se, {}).items():
                    if _sk.startswith('exit_heads.'):
                        continue
                    if 'out_idx' in _sv and _sv['out_idx']:
                        _snip_excl_out.setdefault(_sk, set()).update(_sv['out_idx'])
                    if 'in_idx' in _sv and _sv['in_idx']:
                        _snip_excl_in.setdefault(_sk, set()).update(_sv['in_idx'])
            if _snip_excl_out and (rnd <= 3 or rnd % 25 == 0):
                logger.info(f"[AGG]rnd={rnd}: SNIP isolation active for {len(_snip_excl_out)} backbone keys")
        _v101_fired_total = 0
        _v101_clients_seen = set()

        for client, fit_res in results:
            local_list = parameters_to_weights(fit_res.parameters)
            n = len(local_list)
            metrics_fit = fit_res.metrics or {}

            _train_lids = getattr(self, "_current_round_train_lids", {}) or {}
            lid_default = _train_lids.get(
                client.cid, before_map.get(client.cid, self.clients_exit.get(client.cid, 0))
            )
            lid, local_keys, _ = self._choose_keyset(
                n, lid_default, local_list, metrics_fit.get("key_sig"), metrics_fit.get("keyset_kind")
            )


            w_i = combined_weights.get(client.cid, 1.0 / len(results))

            width_scale = float(metrics_fit.get("width_scale", self.width_scaling[lid]))

            level_mask = self._masks_for(lid, width_scale)

            local_sd = {k: torch.from_numpy(v).cpu() for k, v in zip(local_keys, local_list)}

            keyset_kind = metrics_fit.get("keyset_kind", "train")
            aggregate_bn = (keyset_kind == "full")

            _is_snip_client = (
                lid < len(self.pruning_mode)
                and str(self.pruning_mode[lid]).lower() == 'snip'
            )
            _do_v96_diag = _is_snip_client and rnd <= 3

            if _do_v96_diag and 'conv1.weight' in local_sd:
                _cv1 = local_sd['conv1.weight']
                _snip_idx = getattr(self, '_exit_index_map', {}).get(lid, {}).get('conv1.weight', {})
                _snip_out = _snip_idx.get('out_idx', [])
                _snip_in = _snip_idx.get('in_idx', [])
                logger.info(f"[AGG-DIAG] rnd={rnd} cid={client.cid} lid={lid}")
                logger.info(f"[AGG-DIAG]   CLIENT SENT conv1.weight: shape={list(_cv1.shape)}, "
                           f"abs_mean={_cv1.abs().mean():.6f}, sum={_cv1.sum():.6f}")
                logger.info(f"[AGG-DIAG]   SNIP out_idx ({len(_snip_out)} ch): {_snip_out[:8]}...")
                logger.info(f"[AGG-DIAG]   SNIP in_idx ({len(_snip_in)} ch): {_snip_in[:8]}...")

                if len(_snip_out) > 0 and len(_snip_in) > 0:
                    _expect_shape = [len(_snip_out), len(_snip_in), 3, 3]
                    logger.info(f"[AGG-DIAG]   Expected pruned shape: {_expect_shape}, "
                               f"Actual: {list(_cv1.shape)}, "
                               f"MATCH={list(_cv1.shape)==_expect_shape}")

                if 'conv1.weight' in acc:
                    _acc_pre = acc['conv1.weight']
                    _cnt_pre = count['conv1.weight']
                    for _si in _snip_out[:3]:
                        logger.info(f"[AGG-DIAG]   PRE-scatter acc[{_si},:,0,0]={_acc_pre[_si,:,0,0].tolist()}, "
                                   f"count={_cnt_pre[_si,0,0,0].item():.4f}")

            client_agg_count = 0
            _v93_eh_skipped = 0
            _v96_scatter_paths = {}

            for k, l in local_sd.items():
                if k.startswith("exit_heads."):
                    _eh_idx = int(k.split(".")[1])
                    if _eh_idx != lid:
                        _v93_eh_skipped += 1
                        continue

                if _is_bn_buffer(k):
                    if not aggregate_bn:
                        continue
                    if k not in full_sd:
                        continue
                    g_full = full_sd[k]

                    use_snip_bn = (
                        lid in getattr(self, "_exit_index_map", {})
                        and lid < len(self.pruning_mode)
                        and str(self.pruning_mode[lid]).lower() == "snip"
                    )

                    if use_snip_bn and g_full.ndim == 1:
                        conv_key = k.replace(".running_mean", ".weight").replace(".running_var", ".weight")
                        conv_key = conv_key.replace("bn1", "conv1").replace("bn2", "conv2")
                        if ".downsample.1" in conv_key:
                            conv_key = conv_key.replace(".downsample.1", ".downsample.0")

                        idxmap = self._exit_index_map.get(lid, {}).get(conv_key, {})
                        out_idx = idxmap.get("out_idx")

                        if out_idx is not None and len(out_idx) == l.numel():
                            _scatter_snip_1d(acc[k], count[k], l.to(acc[k].dtype), out_idx, w_i)
                            client_agg_count += 1
                            if _do_v96_diag: _v96_scatter_paths[k] = f"bn_snip_scatter(idx={out_idx[:3]})"
                            continue

                    m = level_mask.get(k, None)

                    if m is not None and m.numel() == g_full.numel():
                        m_flat = m.view(-1)
                        l_flat = l.view(-1)
                        mask_count = int(m_flat.sum().item())
                        local_count = int(l_flat.numel())

                        if mask_count == local_count:
                            acc[k].view(-1)[m_flat] += (l_flat * w_i).to(acc[k].dtype)
                            count[k].view(-1)[m_flat] += w_i
                            client_agg_count += 1
                            if _do_v96_diag: _v96_scatter_paths[k] = f"bn_PREFIX_mask(count={mask_count})"
                        elif local_count <= mask_count:
                            mask_indices = m_flat.nonzero(as_tuple=True)[0][:local_count]
                            acc[k].view(-1)[mask_indices] += (l_flat * w_i).to(acc[k].dtype)
                            count[k].view(-1)[mask_indices] += w_i
                            client_agg_count += 1
                            if _do_v96_diag: _v96_scatter_paths[k] = f"bn_PREFIX_partial({local_count}/{mask_count})"
                    elif list(l.shape) == list(g_full.shape):
                        acc[k] += (l * w_i).to(acc[k].dtype)
                        count[k] += w_i
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = "bn_shape_match"
                    elif l.numel() <= g_full.numel():
                        region = tuple(slice(0, min(ls, gs)) for ls, gs in zip(l.shape, g_full.shape))
                        acc[k][region] += (l * w_i).to(acc[k].dtype)
                        count[k][region] += w_i
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = "bn_prefix_fallback"
                    continue

                if k not in full_sd:
                    continue

                g_full = full_sd[k]
                m = level_mask.get(k, None)

                use_snip_scatter = False

                if rnd <= 2 and m is not None and 'conv1' in k and 'weight' in k:
                    mask_sum = int(m.sum().item()) if hasattr(m, 'sum') else 0
                    print(f"[AGG][rnd={rnd}] {k}: local={list(l.shape)}, global={list(g_full.shape)}, mask_true={mask_sum}")

                if k.startswith("exit_heads.") and not use_snip_scatter and rnd <= 2:
                    print(f"[AGG][EH-NOSCATTER] lid={lid} {k}: ndim={g_full.ndim} local={list(l.shape)} global={list(g_full.shape)} mask={'set' if m is not None else 'None'}")
                if (k.startswith("exit_heads.")
                    and not use_snip_scatter
                    and _is_snip_client
                    and list(l.shape) == list(g_full.shape)):
                    acc[k] += (l * w_i).to(acc[k].dtype)
                    count[k] += w_i
                    client_agg_count += 1
                    if _do_v96_diag: _v96_scatter_paths[k] = f"EH_direct({list(l.shape)})"
                    if rnd <= 2:
                        print(f"[AGG]lid={lid} {k}: direct aggregation (exact shape match, SNIP exit head)")
                    continue
                if (k.startswith("exit_heads.")
                        and all(str(p).lower() == "none" for p in self.pruning_mode)):
                    if list(l.shape) == list(g_full.shape):
                        acc[k] += (l * w_i).to(acc[k].dtype)
                        count[k] += w_i
                    else:
                        region = tuple(slice(0, min(int(ls), int(gs)))
                                       for ls, gs in zip(l.shape, g_full.shape))
                        acc[k][region] += (l[region] * w_i).to(acc[k].dtype)
                        count[k][region] += w_i
                    client_agg_count += 1
                    if rnd <= 2:
                        print(f"[AGG][vit-eh-fix] lid={lid} {k}: no-prune exit-head aggregate "
                              f"local={list(l.shape)} global={list(g_full.shape)}")
                    continue

                if not getattr(self, "_snip_any", False):
                    if g_full.ndim == l.ndim and g_full.ndim > 0:
                        min_shape = tuple(min(int(gs), int(ls))
                                          for gs, ls in zip(g_full.shape, l.shape))
                        if all(ms > 0 for ms in min_shape):
                            region = tuple(slice(0, ms) for ms in min_shape)
                            acc[k][region] += (l[region] * w_i).to(acc[k].dtype)
                            count[k][region] += w_i
                            client_agg_count += 1
                            if _do_v96_diag:
                                _v96_scatter_paths[k] = f"NOSNIP_WIDTH_PREFIX({list(min_shape)})"
                    elif list(l.shape) == list(g_full.shape):
                        acc[k] += (l * w_i).to(acc[k].dtype)
                        count[k] += w_i
                        client_agg_count += 1
                        if _do_v96_diag:
                            _v96_scatter_paths[k] = "NOSNIP_WIDTH_exact"
                    continue

                if m is None:
                    if g_full.ndim == l.ndim and g_full.ndim > 0:
                        min_shape = tuple(min(int(gs), int(ls)) for gs, ls in zip(g_full.shape, l.shape))
                        if all(m > 0 for m in min_shape):
                            region = tuple(slice(0, m) for m in min_shape)

                            acc[k][region] += (l[region] * w_i).to(acc[k].dtype)
                            count[k][region] += w_i
                            client_agg_count += 1
                            if _do_v96_diag: _v96_scatter_paths[k] = f"NO_MASK_PREFIX({list(min_shape)})"
                    elif list(l.shape) == list(g_full.shape):
                        acc[k] += (l * w_i).to(acc[k].dtype)
                        count[k] += w_i
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = "NO_MASK_exact"
                    else:
                        if _do_v96_diag: _v96_scatter_paths[k] = "NO_MASK_SKIPPED!"
                    continue

                use_snip_scatter = (
                    lid in getattr(self, "_exit_index_map", {})
                    and k in self._exit_index_map.get(lid, {})
                    and lid < len(self.pruning_mode)
                    and str(self.pruning_mode[lid]).lower() == "snip"
                )


                if use_snip_scatter:
                    idxmap = self._exit_index_map[lid].get(k, {})
                    out_idx = idxmap.get("out_idx")
                    in_idx = idxmap.get("in_idx")
                    if k.startswith("exit_heads.") and rnd <= 2:
                        print(f"[AGG][EH] lid={lid} {k}: ndim={g_full.ndim} local={list(l.shape)} global={list(g_full.shape)} "
                              f"out_idx={'None' if out_idx is None else len(out_idx)} "
                              f"in_idx={'None' if in_idx is None else len(in_idx)}")

                    if g_full.ndim == 4 and out_idx is not None and in_idx is not None:
                        _scatter_snip_4d(acc[k], count[k], l.to(acc[k].dtype), out_idx, in_idx, w_i)
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_4d(out={out_idx[:3]},in={in_idx[:3]})"
                        if rnd <= 2 and ('conv1' in k or 'conv2' in k or 'downsample' in k):
                            print(f"[AGG][SNIP] {k}: scattered with out_idx={out_idx[:5]}..., in_idx={in_idx[:5]}...")
                    elif g_full.ndim == 4 and out_idx is None and in_idx is not None:
                        out_full = list(range(l.shape[0]))
                        _scatter_snip_4d(acc[k], count[k], l.to(acc[k].dtype), out_full, in_idx, w_i)
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_4d_in_only(in={in_idx[:3]})"
                        if rnd <= 2:
                            logger.info(f"[AGG][SNIP] {k}: exit head conv, out_full={l.shape[0]}, in_idx={in_idx[:5]}...")
                    elif g_full.ndim == 1 and out_idx is not None:
                        _scatter_snip_1d(acc[k], count[k], l.to(acc[k].dtype), out_idx, w_i)
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_1d(out={out_idx[:3]})"
                    elif g_full.ndim == 2 and out_idx is not None and in_idx is not None:
                        _scatter_snip_2d_both(acc[k], count[k], l.to(acc[k].dtype), out_idx, in_idx, w_i)
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_2d_both(out={out_idx[:3]},in={in_idx[:3]})"
                    elif g_full.ndim == 2 and in_idx is not None:
                        _scatter_snip_2d(acc[k], count[k], l.to(acc[k].dtype), in_idx, w_i)
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_2d(in={in_idx[:3]})"
                    else:
                        if k.startswith("exit_heads.") and rnd <= 3:
                            logger.warning(f"[AGG]exit_head key {k} using shape fallback! "
                                          f"ndim={g_full.ndim} out_idx={'set' if out_idx else 'None'} "
                                          f"in_idx={'set' if in_idx else 'None'} local={list(l.shape)}")
                        min_shape = tuple(min(int(gs), int(ls)) for gs, ls in zip(g_full.shape, l.shape))
                        if all(m > 0 for m in min_shape):
                            region = tuple(slice(0, m) for m in min_shape)
                            acc[k][region] += (l[region] * w_i).to(acc[k].dtype)
                            count[k][region] += w_i
                            client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"SNIP_FALLBACK_PREFIX!"
                        if not k.startswith("exit_heads."):
                            _tf = getattr(self, "_snip_trunk_fb_keys", None)
                            if _tf is None:
                                _tf = set(); self._snip_trunk_fb_keys = _tf
                            self._snip_trunk_fb_round = getattr(self, "_snip_trunk_fb_round", 0) + 1
                            if k not in _tf:
                                _tf.add(k)
                                logger.error(f"[SNIP-DIAG][TRUNK-FALLBACK rnd={rnd}] lid={lid} key='{k}' "
                                             f"ndim={g_full.ndim} out_idx={'set' if out_idx is not None else 'None'} "
                                             f"in_idx={'set' if in_idx is not None else 'None'} local={list(l.shape)} "
                                             f"global={list(g_full.shape)} -> sparse weights mis-scattered to PREFIX channels")
                    continue

                if m.numel() != g_full.numel():
                    m = m.reshape(g_full.shape)

                m_flat, l_flat = m.view(-1), l.view(-1)
                mask_count = int(m_flat.sum().item())
                local_count = int(l_flat.numel())

                if (list(l.shape) == list(g_full.shape)
                    and mask_count < local_count
                    and mask_count > 0):
                    import os as _os_gf
                    _gru_dbg = (_os_gf.environ.get("SNOWFL_GRU_SERVER_LOG", "") == "1"
                                and k.startswith("gru_layers.") and rnd <= 5)
                    _e1_on = _os_gf.environ.get("SNOWFL_GRU_FULLWRITE", "1") != "0"
                    _e1_all_keys = _os_gf.environ.get("SNOWFL_E1_ALL_KEYS", "") == "1"
                    if _e1_on and (k.startswith("gru_layers.") or _e1_all_keys):
                        acc[k] += (l * w_i).to(acc[k].dtype)
                        count[k] += w_i
                        client_agg_count += 1
                        if _do_v96_diag: _v96_scatter_paths[k] = f"GRUFIX_E1_full_write"
                        if _gru_dbg:
                            logger.info(f"[GRU][E1] rnd={rnd} cid={client.cid} lid={lid} "
                                        f"key={k} shape={list(l.shape)} mask={mask_count}/{local_count} "
                                        f"w_i={w_i:.4f} -> full-write")
                        continue
                    acc[k].view(-1)[m_flat] += (l_flat[m_flat] * w_i).to(acc[k].dtype)
                    count[k].view(-1)[m_flat] += w_i
                    client_agg_count += 1
                    if _do_v96_diag: _v96_scatter_paths[k] = f"GRUFIX_fullclient+mask({mask_count}/{local_count})"
                    if _gru_dbg:
                        logger.info(f"[GRU][MASK] rnd={rnd} cid={client.cid} lid={lid} "
                                    f"key={k} shape={list(l.shape)} mask={mask_count}/{local_count} "
                                    f"w_i={w_i:.4f} -> masked-write (E1 OFF)")
                    continue


                if mask_count == local_count:
                    if (getattr(self, 'enable_v101_isolation', True)
                        and (not _is_snip_client)
                        and (k in _snip_excl_out or k in _snip_excl_in)):
                        _g_shape = tuple(g_full.shape)
                        _excl_o = _snip_excl_out.get(k, set())
                        _excl_i = _snip_excl_in.get(k, set())
                        _keep = torch.ones(_g_shape, dtype=torch.bool)
                        if len(_g_shape) >= 1:
                            for _o in _excl_o:
                                if 0 <= _o < _g_shape[0]:
                                    _keep[_o] = False
                        if len(_g_shape) >= 2:
                            for _ii in _excl_i:
                                if 0 <= _ii < _g_shape[1]:
                                    _keep[:, _ii] = False
                        _keep_flat = _keep.view(-1)
                        if m_flat.all():
                            acc[k].view(-1)[_keep_flat] += (l_flat[_keep_flat] * w_i).to(acc[k].dtype)
                            count[k].view(-1)[_keep_flat] += w_i
                        else:
                            _m_idx = m_flat.nonzero(as_tuple=True)[0]
                            _keep_at_m = _keep_flat[_m_idx]
                            acc[k].view(-1)[_m_idx[_keep_at_m]] += (l_flat[_keep_at_m] * w_i).to(acc[k].dtype)
                            count[k].view(-1)[_m_idx[_keep_at_m]] += w_i
                        client_agg_count += 1
                        _v101_fired_total += 1
                        _v101_clients_seen.add(client.cid)
                        if _do_v96_diag: _v96_scatter_paths[k] = f"NONSNIP_excl(o={len(_excl_o)},i={len(_excl_i)})"
                    else:
                        acc[k].view(-1)[m_flat] += (l_flat * w_i).to(acc[k].dtype)
                        count[k].view(-1)[m_flat] += w_i
                        client_agg_count += 1
                    import os as _os_audit
                    if (_os_audit.environ.get("SNOWFL_GRU_SERVER_LOG", "") == "1"
                        and k.startswith("gru_layers.") and rnd <= 5):
                        logger.info(f"[GRU][STD-MASK_EQ_LOCAL] rnd={rnd} cid={client.cid} "
                                    f"lid={lid} key={k} shape={list(l.shape)} "
                                    f"mask=local={mask_count} w_i={w_i:.4f} -> standard scatter")
                elif local_count <= mask_count:
                    mask_indices = m_flat.nonzero(as_tuple=True)[0][:local_count]
                    acc[k].view(-1)[mask_indices] += (l_flat * w_i).to(acc[k].dtype)
                    count[k].view(-1)[mask_indices] += w_i
                    client_agg_count += 1
                else:
                    logger.error(f"[AGG][DROP] {k}: local {l_flat.numel()} > mask {int(mask_count)} - update DROPPED (floor/round desync?)")

            used_prefix += client_agg_count
            if _v93_eh_skipped > 0 and rnd <= 3:
                logger.info(f"[AGG]cid={client.cid} lid={lid}: skipped {_v93_eh_skipped} cross-exit exit_head keys")

            if _do_v96_diag and _v96_scatter_paths:
                _path_counts = {}
                _problematic = []
                for _pk, _pv in _v96_scatter_paths.items():
                    _ptype = _pv.split('(')[0]
                    _path_counts[_ptype] = _path_counts.get(_ptype, 0) + 1
                    if 'PREFIX' in _pv or 'FALLBACK' in _pv or 'SKIPPED' in _pv:
                        _problematic.append((_pk, _pv))
                logger.info(f"[AGG-DIAG] cid={client.cid} lid={lid}: scatter path summary: {_path_counts}")
                if _problematic:
                    logger.warning(f"[AGG-DIAG] cid={client.cid}: {len(_problematic)} PROBLEMATIC paths (should use SNIP scatter):")
                    for _pk, _pv in _problematic[:10]:
                        logger.warning(f"[AGG-DIAG]   {_pk}: {_pv}")
                if 'conv1.weight' in acc:
                    _acc_post = acc['conv1.weight']
                    _cnt_post = count['conv1.weight']
                    _snip_out = getattr(self, '_exit_index_map', {}).get(lid, {}).get('conv1.weight', {}).get('out_idx', [])
                    for _si in _snip_out[:3]:
                        logger.info(f"[AGG-DIAG]   POST-scatter acc[{_si},:,0,0]={_acc_post[_si,:,0,0].tolist()}, "
                                   f"count={_cnt_post[_si,0,0,0].item():.4f}")

        logger.info(f"[SNOWFL][AGG] rnd={rnd} used_prefix={used_prefix} owen_weighted={use_owen_in_agg} n_clients={len(results)}")

        if rnd <= 5 or rnd % 25 == 0:
            try:
                import numpy as _np
                _ov_arr = _np.array([float(owen_values.get(c.cid, 1.0)) for c, _ in results], dtype=float) if owen_values else _np.array([])
                _cw_arr = _np.array(list(combined_weights.values()), dtype=float) if combined_weights else _np.array([])
                _per_exit = {lid: round(sum(combined_weights[c] for c in cids), 4) for lid, cids in _exit_groups.items()}
                logger.info(
                    f"[rnd {rnd}][AGG] "
                    f"owen_values: n={_ov_arr.size} mean={_ov_arr.mean() if _ov_arr.size else 0:.3f} "
                    f"std={_ov_arr.std() if _ov_arr.size else 0:.3f} "
                    f"min={_ov_arr.min() if _ov_arr.size else 0:.3f} max={_ov_arr.max() if _ov_arr.size else 0:.3f} | "
                    f"combined_weights: mean={_cw_arr.mean() if _cw_arr.size else 0:.3f} "
                    f"std={_cw_arr.std() if _cw_arr.size else 0:.4f} "
                    f"min={_cw_arr.min() if _cw_arr.size else 0:.3f} max={_cw_arr.max() if _cw_arr.size else 0:.3f} | "
                    f"per_exit_share={_per_exit} | "
                    f"v101_isolation_fired={_v101_fired_total} non_snip_clients_isolated={len(_v101_clients_seen)}"
                )
            except Exception as _ev:
                logger.info(f"[rnd {rnd}][AGG] summary failed: {_ev}")

        if rnd <= 3 and getattr(self, '_snip_any', False):
            for _eidx in range(min(3, len(self.pruning_mode))):
                if str(self.pruning_mode[_eidx]).lower() != 'snip':
                    continue
                _snip_out = self._exit_index_map.get(_eidx, {}).get('conv1.weight', {}).get('out_idx', [])
                if not _snip_out or 'conv1.weight' not in count:
                    continue
                _cnt = count['conv1.weight']
                _ac = acc['conv1.weight']
                _full = full_sd['conv1.weight']
                _snip_counts = [_cnt[i,0,0,0].item() for i in _snip_out[:5]]
                _all_ch = set(range(_cnt.shape[0]))
                _non_snip = sorted(_all_ch - set(_snip_out))[:5]
                _non_snip_counts = [_cnt[i,0,0,0].item() for i in _non_snip]
                logger.info(f"[AGG-DIAG] POST-AGG exit={_eidx}: SNIP positions count={_snip_counts}, "
                           f"non-SNIP positions count={_non_snip_counts}")
                _zero_count = (_cnt == 0).sum().item()
                _total = _cnt.numel()
                logger.info(f"[AGG-DIAG] POST-AGG conv1.weight: {_zero_count}/{_total} positions have count=0")
                _snip_vals = [(_ac[i,:,0,0] / _cnt[i,:,0,0].clamp(min=1e-8)).abs().mean().item()
                             for i in _snip_out[:3]]
                _non_snip_vals = [(_ac[i,:,0,0] / _cnt[i,:,0,0].clamp(min=1e-8)).abs().mean().item()
                                 for i in _non_snip[:3]]
                logger.info(f"[AGG-DIAG] POST-AGG conv1 avg abs values: SNIP={_snip_vals}, non-SNIP={_non_snip_vals}")
                break

        if before_map:
            regrouped = [(c.cid, before_map.get(c.cid, '?'), self.clients_exit.get(c.cid, '?'))
                         for c, _ in results if before_map.get(c.cid) != self.clients_exit.get(c.cid)]
            if regrouped:
                logger.info(f"[SNOWFL][AGG]rnd={rnd}: {len(regrouped)} clients regrouped DURING agg "
                           f"(used before_map lids for scatter). Examples: {regrouped[:3]}")

        for k in self._all_full_keys:
            m = count[k] > 0
            if m.any():
                full_sd[k][m] = (acc[k][m] / count[k][m]).to(full_sd[k].dtype)

        self._zero_dead_channels(full_sd, rnd)

        new_full_list = [full_sd[k].cpu().numpy() for k in self._all_full_keys]
        new_params = weights_to_parameters(new_full_list)
        self._last_global_params = new_params

        _diag_pre = parameters_to_weights(new_params)
        logger.info(f"[SNOWFL][DIAG] rnd={rnd}: Before BN recal: param_count={len(_diag_pre)}, "
                    f"all_full_keys={len(self._all_full_keys)}, "
                    f"conv1.weight mean={np.abs(_diag_pre[0]).mean():.6f}")
        del _diag_pre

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

        try:
            after_map = dict(getattr(self, "clients_exit", {}))
            self._mark_bn_recal_clients(before_map, after_map, rnd)
        except Exception:
            pass

        try:
            if (self.bn_sync_every > 0 and rnd % self.bn_sync_every == 0):
                self._current_round = rnd
                new_params = self._server_bn_recal_apply(new_params)
                if new_params is not None:
                    self._last_global_params = new_params
                _diag_post = parameters_to_weights(new_params)
                logger.info(f"[SNOWFL][DIAG] rnd={rnd}: After BN recal: param_count={len(_diag_post)}, "
                           f"conv1.weight mean={np.abs(_diag_post[0]).mean():.6f}")
                if len(_diag_post) != len(self._all_full_keys):
                    logger.warning(f"[SNOWFL][DIAG] rnd={rnd}: BN RECAL CHANGED KEY COUNT! "
                                  f"{len(self._all_full_keys)} -> {len(_diag_post)}. "
                                  f"This will corrupt _last_global_params!")
                del _diag_post
        except Exception as e:
            import os as _os
            _args = getattr(self.ckp.config.app, "args", None)
            static_bn = True if _args is None else bool(getattr(_args, "static_bn", True))
            if (not static_bn) and _os.environ.get('SNOWFL_BN_SERVER_RECAL', '') == '1':
                raise
            logger.warning("[SERVER][BN] Shadow BN recal skipped: %s", e)

        try:
            masks_src = getattr(self, '_snip_masks_by_exit', None) or getattr(self, '_snip_mask_cache', None)
            if masks_src and isinstance(masks_src, dict) and len(masks_src) > 0:
                self.ckp._snip_masks_by_exit = copy.deepcopy(masks_src)
                logger.info(f"[SNOWFL][AGG] rnd={rnd}: Forwarded {len(masks_src)} SNIP masks to ckp for eval")
            else:
                logger.warning(f"[SNOWFL][AGG] rnd={rnd}: No SNIP masks available to forward to ckp!")
        except Exception as e:
            logger.warning(f"[SNOWFL][AGG] rnd={rnd}: Failed to forward masks to ckp: {e}")

        _shrunk = self._apply_owen_shrink(new_params, rnd)
        if _shrunk is not None and _shrunk is not new_params:
            new_params = _shrunk
            self._last_global_params = new_params

        try:
            self._save_checkpoint(rnd, new_params)
        except Exception as e:
            logger.warning(f"[CHECKPOINT] save failed at rnd={rnd}: {e}")

        return new_params, metrics

    def _save_checkpoint(self, rnd: int, params) -> None:
        cdir = getattr(self, 'checkpoint_dir', '')
        if not cdir: return
        cevery = int(getattr(self, 'checkpoint_every', 25))
        total_rnds = None
        try:
            total_rnds = int(getattr(self.ckp.config.app.run, 'num_rounds', 0))
        except Exception:
            pass
        is_final = (total_rnds is not None and rnd >= total_rnds)
        import os
        os.makedirs(cdir, exist_ok=True)
        try:
            cfg_snapshot = self.ckp.config.toDict() if hasattr(self.ckp.config, 'toDict') else None
        except Exception:
            cfg_snapshot = None
        _val_state = None
        try:
            _cv = getattr(self, 'client_valuation', None)
            if _cv is not None and hasattr(_cv, '__dict__'):
                import io as _io
                _buf = _io.BytesIO(); torch.save(dict(_cv.__dict__), _buf)
                _val_state = dict(_cv.__dict__)
        except Exception:
            _val_state = None
        _lgp_save = None
        try:
            _lgp = getattr(self, '_last_global_params', None)
            if _lgp is not None:
                _lgp_save = parameters_to_weights(_lgp) if hasattr(_lgp, 'tensors') else list(_lgp)
        except Exception:
            _lgp_save = None
        ckpt = {
            'rnd': int(rnd),
            'total_rnds_planned': total_rnds,
            'all_full_keys': list(getattr(self, '_all_full_keys', [])),
            'parameters': parameters_to_weights(params),
            'clients_exit': dict(getattr(self, 'clients_exit', {})),
            'owen_values': dict(getattr(self, '_owen_values', {})),
            'snip_masks_by_exit': getattr(self, '_snip_masks_by_exit', None),
            'snip_mask_by_width': getattr(self, '_snip_mask_by_width', None),
            'snip_mask_cache': getattr(self, '_snip_mask_cache', None),
            'narrow_shapes_by_exit': getattr(self, '_narrow_shapes_by_exit', None),
            'snip_warmup_rescored': bool(getattr(self, '_snip_warmup_rescored', False)),
            'calibrated_bn_buffers': getattr(self, '_calibrated_bn_buffers', None),
            'exit_full_sd_keys': getattr(self, 'exit_full_sd_keys', None),
            'central_snip_enabled': getattr(self, '_central_snip_enabled', False),
            'owen_seen_count': dict(getattr(self, '_owen_seen_count', {}) or {}),
            'owen_last_seen': dict(getattr(self, '_owen_last_seen', {}) or {}),
            'clients_exit_last_change': dict(getattr(self, '_clients_exit_last_change', {}) or {}),
            'last_global_params': _lgp_save,
            'ema_cover_rounds': dict(getattr(self, '_ema_cover_rounds', {}) or {}),
            'exit_index_map': getattr(self, '_exit_index_map', None),
            'gb_layer_count_cache': dict(getattr(self, '_gb_layer_count_cache', {}) or {}),
            'global_snip_scores': getattr(self, '_global_snip_scores', None),
            'valuation_state': _val_state,
            'config_snapshot': cfg_snapshot,
            'strategy_args': {
                'bn_sync_every': self.bn_sync_every,
                'bn_bootstrap': self.bn_bootstrap,
                'bn_calib_source': self.bn_calib_source,
                'bn_calib_batches': self.bn_calib_batches,
                'bn_on_regroup': self.bn_on_regroup,
                'owen_agg_warmup': self.owen_agg_warmup,
                'runtime_owen_schedule': self.runtime_owen_schedule,
                'enable_v101_isolation': self.enable_v101_isolation,
                'owen_clip_floor': self.owen_clip_floor,
                'owen_clip_ceil': self.owen_clip_ceil,
                'owen_agg_mode': self.owen_agg_mode,
                'owen_agg_tau': self.owen_agg_tau,
                'owen_agg_ramp_rounds': self.owen_agg_ramp_rounds,
            },
        }
        latest = os.path.join(cdir, "latest.pt")
        _tmp = latest + ".tmp"
        torch.save(ckpt, _tmp); os.replace(_tmp, latest)
        if is_final or (rnd % max(25, cevery) == 0):
            torch.save(ckpt, os.path.join(cdir, f"round_{rnd:04d}.pt"))
        logger.info(
            f"[CHECKPOINT] rnd={rnd} saved to {latest} "
            f"(params={len(ckpt['all_full_keys'])} keys, clients_exit={len(ckpt['clients_exit'])}, "
            f"owen_values={len(ckpt['owen_values'])}, seen={len(ckpt.get('owen_seen_count',{}))}, final={is_final})"
        )

    def _maybe_load_checkpoint(self) -> Optional[int]:
        if getattr(self, '_checkpoint_loaded', False):
            return None
        path = getattr(self, 'load_checkpoint_path', '')
        if not path:
            self._checkpoint_loaded = True
            return None
        import os
        if not os.path.exists(path):
            logger.warning(f"[CHECKPOINT] load path does not exist: {path}")
            self._checkpoint_loaded = True
            return None
        ckpt = torch.load(path, map_location='cpu')
        self._all_full_keys = ckpt.get('all_full_keys', getattr(self, '_all_full_keys', []))
        self.clients_exit = ckpt.get('clients_exit', {})
        self._owen_values = ckpt.get('owen_values', {})
        self._owen_resume_guard = True
        snip_e = ckpt.get('snip_masks_by_exit')
        if snip_e is not None:
            self._snip_masks_by_exit = snip_e
        snip_w = ckpt.get('snip_mask_by_width')
        if snip_w is not None:
            self._snip_mask_by_width = snip_w
        snip_c = ckpt.get('snip_mask_cache')
        if snip_c is not None:
            self._snip_mask_cache = snip_c
        elif snip_e is not None:
            self._snip_mask_cache = copy.deepcopy(snip_e)
        if 'snip_warmup_rescored' in ckpt:
            self._snip_warmup_rescored = bool(ckpt.get('snip_warmup_rescored'))
        elif snip_e is not None:
            self._snip_warmup_rescored = True
        try:
            if snip_e is not None and hasattr(self, 'ckp'):
                self.ckp._snip_masks_by_exit = copy.deepcopy(self._snip_masks_by_exit)
                print(f"[SNIP-RESUME] restored masks+cache for exits "
                      f"{sorted(self._snip_masks_by_exit.keys()) if isinstance(self._snip_masks_by_exit, dict) else '?'} "
                      f"(warmup_rescored={getattr(self, '_snip_warmup_rescored', False)}) -> geometry FROZEN across resume")
        except Exception:
            pass
        _ns = ckpt.get('narrow_shapes_by_exit')
        if _ns:
            self._narrow_shapes_by_exit = _ns
            print(f"[SNIP-RESUME][NARROW-SHAPES] restored head/fc narrow shapes for exits "
                  f"{sorted(_ns.keys())} -> e0 head geometry survives the chunk boundary")
        elif getattr(self, '_snip_masks_by_exit', None):
            print("[SNIP-RESUME][NARROW-SHAPES][WARN] ckpt has masks but NO narrow_shapes "
                  "(pre-fix checkpoint) -> FORCING D3 head-shape rebuild from restored masks")
            try:
                import os as _os_d3
                _gb_on = (_os_d3.environ.get("SNOWFL_SNIP_GLOBAL_BUDGET", "0") != "0"
                          or _os_d3.environ.get("SNOWFL_SNIP_BUDGET", "").strip().lower() == "global")
                _is_conv = not (getattr(self, "_arch_is_recurrent", lambda: False)()
                                or getattr(self, "_arch_is_vit", lambda: False)())
                if _gb_on and _is_conv and isinstance(self._snip_masks_by_exit, dict):
                    from src.utils import get_func_from_config as _gffc
                    from src.models.snip_utils import hard_prune_resnet as _hpr_rs
                    _arch_fn = _gffc(self.net_config)
                    for _ei, _mask in sorted(self._snip_masks_by_exit.items()):
                        if not _mask:
                            continue
                        _na = copy.deepcopy(self.net_config.args)
                        _na["depth"] = self.blks_to_exit[_ei] + 1
                        _na["blks_to_exit"] = self.blks_to_exit[:_ei + 1]
                        _na["no_of_exits"] = _ei + 1
                        _na["width_scale"] = 1.0
                        _mdl = _arch_fn(device="cpu", **_na)
                        _pruned = _hpr_rs(_mdl, {k: list(v) for k, v in _mask.items()},
                                          width_scale=float(self.width_scaling[_ei]))
                        _ns_f = dict(self._narrow_shapes_by_exit.get(_ei, {}))
                        _upd = 0
                        for _k, _v in _pruned.state_dict().items():
                            if (_k.startswith("exit_heads.") or (".fc." in _k)) and _ns_f.get(_k) != tuple(_v.shape):
                                _ns_f[_k] = tuple(_v.shape); _upd += 1
                        self._narrow_shapes_by_exit[_ei] = _ns_f
                        print(f"[SNIP-RESUME][NARROW-SHAPES][D3-FORCE] exit {_ei}: rebuilt {_upd} head/fc shapes from restored mask")
            except Exception as _d3e:
                print(f"[SNIP-RESUME][NARROW-SHAPES][D3-FORCE] FAILED: {_d3e} -> e0 head geometry may be stale until next rebuild")
        bn_buf = ckpt.get('calibrated_bn_buffers')
        if bn_buf is not None:
            self._calibrated_bn_buffers = bn_buf
        e_keys = ckpt.get('exit_full_sd_keys')
        if e_keys is not None:
            self.exit_full_sd_keys = e_keys
        self._central_snip_enabled = bool(ckpt.get('central_snip_enabled', False))
        if 'owen_seen_count' in ckpt:
            self._owen_seen_count = dict(ckpt.get('owen_seen_count', {}) or {})
        if 'owen_last_seen' in ckpt:
            self._owen_last_seen = dict(ckpt.get('owen_last_seen', {}) or {})
        if 'clients_exit_last_change' in ckpt:
            self._clients_exit_last_change = dict(ckpt.get('clients_exit_last_change', {}) or {})
        if 'ema_cover_rounds' in ckpt:
            self._ema_cover_rounds = dict(ckpt.get('ema_cover_rounds', {}) or {})
        _lgp = ckpt.get('last_global_params')
        if _lgp is not None:
            try:
                from flwr.common import weights_to_parameters as _w2p
                self._last_global_params = _w2p(_lgp)
            except Exception:
                pass
        _eim = ckpt.get('exit_index_map')
        if _eim is not None:
            self._exit_index_map = _eim
        if 'gb_layer_count_cache' in ckpt:
            self._gb_layer_count_cache = dict(ckpt.get('gb_layer_count_cache', {}) or {})
        _gss = ckpt.get('global_snip_scores')
        if _gss is not None:
            self._global_snip_scores = _gss
        _vst = ckpt.get('valuation_state')
        if _vst is not None and getattr(self, 'client_valuation', None) is not None:
            try:
                self.client_valuation.__dict__.update(_vst)
            except Exception:
                pass
        self._checkpoint_loaded = True
        rnd_restored = int(ckpt.get('rnd', 0))
        logger.info(
            f"[CHECKPOINT] LOADED from {path}: rnd={rnd_restored}, "
            f"clients_exit={len(self.clients_exit)}, owen_values={len(self._owen_values)}"
        )
        return rnd_restored

    def _zero_dead_channels(self, full_sd: Dict[str, torch.Tensor], rnd: int) -> None:
        if not getattr(self, "_snip_any", False):
            return

        any_full_width = False
        for exit_i in range(len(self.width_scaling)):
            if float(self.width_scaling[exit_i]) >= 0.999:
                any_full_width = True
                break

        if any_full_width:
            if rnd <= 2:
                logger.info(f"[ZERO_DEAD] rnd={rnd}: Skipping zeroing - full-width exit detected")
            return

        kept_out_union: Dict[str, set] = {}
        kept_in_union: Dict[str, set] = {}

        for exit_i in range(len(self.pruning_mode)):
            if str(self.pruning_mode[exit_i]).lower() != "snip":
                continue
            if exit_i not in getattr(self, "_exit_index_map", {}):
                continue

            idxmap = self._exit_index_map[exit_i]

            for k, spec in idxmap.items():
                out_idx = spec.get("out_idx")
                in_idx = spec.get("in_idx")

                if out_idx is not None:
                    if k not in kept_out_union:
                        kept_out_union[k] = set()
                    kept_out_union[k].update(out_idx)

                if in_idx is not None:
                    if k not in kept_in_union:
                        kept_in_union[k] = set()
                    kept_in_union[k].update(in_idx)

        zeroed_count = 0

        for k in full_sd.keys():
            t = full_sd[k]
            out_set = kept_out_union.get(k)
            in_set = kept_in_union.get(k)

            if t.ndim == 4:
                O, I = t.shape[0], t.shape[1]

                if out_set is not None:
                    for o in range(O):
                        if o not in out_set:
                            t[o, :, :, :] = 0.0
                            zeroed_count += 1

                if in_set is not None and out_set is not None:
                    for o in out_set:
                        if o < O:
                            for i in range(I):
                                if i not in in_set:
                                    t[o, i, :, :] = 0.0
                                    zeroed_count += 1

            elif t.ndim == 1 and out_set is not None:
                C = t.shape[0]
                for c in range(C):
                    if c not in out_set:
                        t[c] = 0.0
                        zeroed_count += 1

            elif t.ndim == 2 and in_set is not None:
                O, I = t.shape
                for i in range(I):
                    if i not in in_set:
                        t[:, i] = 0.0
                        zeroed_count += 1

        if rnd <= 2 and zeroed_count > 0:
            logger.info(f"[ZERO_DEAD] rnd={rnd}: Zeroed {zeroed_count} dead channel positions across {len(kept_out_union)} keys")


    def _load_agg_weights_len_aware(self, model, weights_np_list):
        from src.models.model_utils import set_partial_weights

        full_keys = list(model.state_dict().keys())

        try:
            train_keys = list(self.global_sd_keys)
        except Exception:
            train_keys = [k for k, _ in model.named_parameters()]

        n_w = len(weights_np_list)
        if n_w == len(full_keys):
            update_keys = full_keys
            kind = "full"
        elif n_w == len(train_keys):
            update_keys = train_keys
            kind = "trainables"
        else:
            try:
                gf = list(self.global_full_sd_keys)
                if n_w == len(gf):
                    update_keys = gf
                    kind = "global_full"
                else:
                    raise ValueError
            except Exception:
                raise ValueError(
                    f"_load_agg_weights_len_aware: no key list matches payload length "
                    f"(weights={n_w}, train_keys={len(train_keys)}, full_keys={len(full_keys)})"
                )

        logger.debug("[SERVER][BN] Loading %s (%d tensors) into shadow model.", kind, n_w)
        set_partial_weights(model, update_keys, weights_np_list)

    def configure_fit(self, rnd, parameters: Parameters, client_manager):
        if not hasattr(self, "_central_snip_enabled"): self._central_snip_enabled = False
        if not hasattr(self, "_snip_any"):             self._snip_any = False
        if not hasattr(self, "_snip_masks_by_exit"):   self._snip_masks_by_exit = {}
        if not hasattr(self, "_snip_mask_cache"):      self._snip_mask_cache = None
        if not hasattr(self, "_client_mask_sig"):      self._client_mask_sig = {}
        if not hasattr(self, "_bn_recal_next"):        self._bn_recal_next = set()
        if not hasattr(self, "clients_exit") or not isinstance(self.clients_exit, dict):
            self.clients_exit = {}

        self._maybe_force_off_vit_snip()

        has_owen = (hasattr(self, "client_valuation") and self.client_valuation is not None
                    and bool(getattr(self, "owen_enabled", True)))

        uses_snip = getattr(self, "_snip_any", False)

        bn_active = (self.bn_sync_every > 0 and rnd % self.bn_sync_every == 0) or bool(self._bn_recal_next)

        if not has_owen and not uses_snip and not bn_active:
            logger.info(f"[SNOWFL][CFG] rnd={rnd} No Owen/SNIP/BN configured -> using ScaleFL configure_fit directly")
            return super().configure_fit(rnd, getattr(self, "_last_global_params", parameters), client_manager)

        if self._snip_any:
            for exit_i in range(self.no_of_exits):
                width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
                if width_scale >= 0.999:
                    continue
                if str(self.pruning_mode[exit_i]).lower() == "snip":
                    if exit_i not in getattr(self, "_exit_index_map", {}):
                        print(f"[SERVER][SNIP] Preparing indices for exit {exit_i}...")
                        self._prepare_exit_indices_for_round(exit_i)

        if self._snip_any:
            need_cold = not getattr(self, "_snip_mask_cache", None)
            need_refresh = (getattr(self, "_snip_mask_cache", None) is not None
                            and getattr(self, "_snip_refresh_every", 0) > 0
                            and rnd % self._snip_refresh_every == 0)
            import os as _os_w
            _warmup_env = _os_w.environ.get("SNOWFL_SNIP_WARMUP", "")
            _warmup = (int(_warmup_env) if _warmup_env.strip()
                       else int(getattr(self.ckp.config.app.args, "snip_warmup_rounds", 0) or 0))
            need_warmup_rescore = (_warmup > 0 and rnd > _warmup
                                   and getattr(self, "_snip_mask_cache", None) is not None
                                   and not getattr(self, "_snip_warmup_rescored", False))
            _snip_refresh_on = self._central_snip_enabled or __import__("os").environ.get("SNOWFL_SNIP_REFRESH_FORCE") == "1"
            if need_cold or (_snip_refresh_on and need_refresh) or need_warmup_rescore:
                msg = ("cold start" if need_cold else
                       (f"WARMUP-RESCORE @ round {rnd} (trained global, W={_warmup})"
                        if need_warmup_rescore else f"periodic refresh @ round {rnd}"))
                print(f"[SERVER][SNIP] Computing per-exit masks on central VAL ({msg})...")
                if (not need_cold and need_refresh) or need_warmup_rescore:
                    self._global_snip_scores = None
                    self._gb_layer_count_cache = {}
                    self._perexit_snip_scores = None
                if need_warmup_rescore:
                    self._snip_warmup_rescored = True
                    self._exit_index_map = {}
                    self._gb_layer_count_cache = {}
                self._snip_masks_by_exit = self._compute_central_masks_for_exits()
                self._snip_mask_cache = copy.deepcopy(self._snip_masks_by_exit)
                try:
                    self._log_mask_hash(f"snowfl-rescore r{rnd}")
                except Exception:
                    pass
                for exit_i in range(self.no_of_exits):
                    width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
                    if width_scale < 0.999:
                        self._prepare_exit_indices_for_round(exit_i)

        base = super().configure_fit(rnd, getattr(self, "_last_global_params", parameters), client_manager)
        if not base:
            return base

        do_all = "*" in self._bn_recal_next
        bn_targets = set() if do_all else set(self._bn_recal_next)
        consumed = set()

        def _client_lid(cid: str) -> int:
            try:
                app_mode = getattr(self.ckp.config.app.args, "mode", "multi_tier")
            except Exception:
                app_mode = "multi_tier"
            if str(app_mode).lower() == "maximum":
                return max(0, self.no_of_exits - 1)
            return int(cid) % max(1, self.no_of_exits)

        if __import__("os").environ.get("SNOWFL_FIX_TIERS", "0") == "1" and not getattr(self, "_fix_tiers_banner", False):
            self._fix_tiers_banner = True
            logger.info("[SNOWFL][CFG][FIXED-TIERS] ON: every client keeps its initial tier for the whole run (no empty-exit moves, no regroup)")
        exit_counts = {i: [] for i in range(self.no_of_exits)}
        for client, _ in base:
            lid = self.clients_exit.get(client.cid, _client_lid(client.cid))
            exit_counts[lid].append(client.cid)

        empty_exits = [e for e in range(self.no_of_exits) if len(exit_counts[e]) == 0]
        if empty_exits:
            logger.warning(f"[SNOWFL][CFG] rnd={rnd} EMPTY EXITS detected: {empty_exits}")

            for empty_exit in empty_exits:
                if __import__("os").environ.get("SNOWFL_FIX_TIERS", "0") == "1":
                    logger.info(f"[SNOWFL][CFG][FIXED-TIERS] rnd={rnd} exit {empty_exit} empty in cohort -> left empty (tiers fixed)")
                    continue
                if __import__("os").environ.get("SNOWFL_TIER_ELIG", "0") == "1" \
                        and (__import__("os").environ.get("SNOWFL_COHORT_MIN", "1") or "1").strip() not in ("0", "1"):
                    continue
                max_exit = max(range(self.no_of_exits), key=lambda e: len(exit_counts[e]))
                if len(exit_counts[max_exit]) > 1:
                    cid_to_move = exit_counts[max_exit].pop()
                    if __import__("os").environ.get("SNOWFL_TIER_ELIG", "0") == "1":
                        from src.server.strategies.utils_snow import device_class_of as _dco
                        _cap = lambda c: _dco(c, self.no_of_exits)
                        _pool = exit_counts[max_exit] + [cid_to_move]
                        _elig = [c for c in _pool if empty_exit <= _cap(c)]
                        if not _elig:
                            exit_counts[max_exit].append(cid_to_move)
                            logger.info(f"[SNOWFL][CFG][TIER-ELIG] rnd={rnd} exit {empty_exit} empty in cohort; no eligible client in exit {max_exit} -> left empty")
                            continue
                        cid_to_move = _elig[-1]
                        exit_counts[max_exit] = [c for c in _pool if c != cid_to_move]
                    exit_counts[empty_exit].append(cid_to_move)
                    self.clients_exit[cid_to_move] = empty_exit
                    logger.info(f"[SNOWFL][CFG] Reassigned client {cid_to_move} from exit {max_exit} to exit {empty_exit}")

        try:
            _cmin = int(__import__("os").environ.get("SNOWFL_COHORT_MIN", "1") or "1")
        except Exception:
            _cmin = 1
        if _cmin > 1 and __import__("os").environ.get("SNOWFL_FIX_TIERS", "0") != "1" \
                and __import__("os").environ.get("SNOWFL_TIER_ELIG", "0") == "1":
            from src.server.strategies.utils_snow import device_class_of as _dco_cm
            _cl_cm = {c: int(_dco_cm(c, self.no_of_exits)) for e in exit_counts for c in exit_counts[e]}
            for _short in range(self.no_of_exits - 1, -1, -1):
                if len(exit_counts[_short]) >= _cmin:
                    continue
                _can = len(exit_counts[_short]) \
                    + sum(1 for e in range(_short) for c in exit_counts[e] if _cl_cm[c] >= _short) \
                    + sum(max(0, len(exit_counts[e]) - _cmin) for e in range(_short + 1, self.no_of_exits))
                if _can < _cmin and _short > 0:
                    for _cid_mv in list(exit_counts[_short]):
                        exit_counts[_short].remove(_cid_mv)
                        exit_counts[_short - 1].append(_cid_mv)
                        self.clients_exit[_cid_mv] = _short - 1
                        logger.info(f"[SNOWFL][CFG][COHORT-MIN] rnd={rnd} exit {_short} not trained this round, client {_cid_mv} joins exit {_short - 1}")
                    continue
                while len(exit_counts[_short]) < _cmin:
                    _sur = [e for e in range(self.no_of_exits) if e != _short and len(exit_counts[e]) > _cmin
                            and any(_cl_cm[c] >= _short for c in exit_counts[e])]
                    if _sur:
                        _donor = max(_sur, key=lambda e: (len(exit_counts[e]), -e))
                    else:
                        _low = [e for e in range(_short) if any(_cl_cm[c] >= _short for c in exit_counts[e])]
                        if not _low:
                            break
                        _donor = max(_low, key=lambda e: (len(exit_counts[e]), -e))
                    _cid_mv = min((c for c in exit_counts[_donor] if _cl_cm[c] >= _short), key=lambda c: (_cl_cm[c], int(c)))
                    exit_counts[_donor].remove(_cid_mv)
                    exit_counts[_short].append(_cid_mv)
                    self.clients_exit[_cid_mv] = _short
                    logger.info(f"[SNOWFL][CFG][COHORT-MIN] rnd={rnd} moved client {_cid_mv} from exit {_donor} to exit {_short}")
        elif _cmin > 1 and __import__("os").environ.get("SNOWFL_FIX_TIERS", "0") != "1":
            _ord = [(int(rnd) + _k) % self.no_of_exits for _k in range(self.no_of_exits)]
            for _short in _ord:
                while len(exit_counts[_short]) < _cmin:
                    _donor = max(_ord, key=lambda e: len(exit_counts[e]))
                    if len(exit_counts[_donor]) <= _cmin:
                        break
                    _cid_mv = exit_counts[_donor].pop()
                    exit_counts[_short].append(_cid_mv)
                    self.clients_exit[_cid_mv] = _short
                    logger.info(f"[SNOWFL][CFG][COHORT-MIN] rnd={rnd} moved client {_cid_mv} from exit {_donor} to exit {_short}")

        dist_str = ", ".join(f"exit{k}:{len(v)}" for k, v in sorted(exit_counts.items()))
        logger.info(f"[SNOWFL][CFG] rnd={rnd} client distribution: {dist_str}")

        patched = []

        if not hasattr(self, "_client_prev_exit"):
            self._client_prev_exit = {}

        try:
            send_full = bool(getattr(self.ckp.config.app.args, "send_full_local_state", True))
        except Exception:
            send_full = True

        self._current_round_train_lids = {}

        for client, fitins in base:
            exit_i = self.clients_exit.get(client.cid, _client_lid(client.cid))
            self._current_round_train_lids[client.cid] = int(exit_i)

            prev_exit = self._client_prev_exit.get(client.cid, None)
            exit_changed = (prev_exit is not None and prev_exit != exit_i)
            if exit_changed:
                logger.info(f"[SNOWFL][CFG] cid={client.cid} EXIT CHANGED: {prev_exit} -> {exit_i} - training with new exit")
                if hasattr(self, "_client_mask_sig") and client.cid in self._client_mask_sig:
                    self._client_mask_sig.pop(client.cid)

            self._client_prev_exit[client.cid] = exit_i

            c = dict(fitins.config or {})

            c["send_full_local_state"] = send_full
            c["keyset_kind"] = "full" if send_full else "train"

            bn_due = do_all or (client.cid in bn_targets)

            width_scale = float(self.width_scaling[exit_i]) if exit_i < len(self.width_scaling) else 1.0
            use_snip_for_exit = (
                getattr(self, "_snip_any", False)
                and exit_i < len(self.pruning_mode)
                and str(self.pruning_mode[exit_i]).lower() == "snip"
                and width_scale < 0.999
            )

            snip = {}
            if use_snip_for_exit:
                try:
                    snip = self._get_mask_for_exit(exit_i)
                except Exception as e1:
                    try:
                        snip = self._mask_for_exit(exit_i)
                    except Exception as e2:
                        pass

                if not snip:
                    snip = getattr(self, "_snip_mask_cache", {}).get(exit_i, {})
                    if not snip:
                        snip = getattr(self, "_snip_masks_by_exit", {}).get(exit_i, {})

            if use_snip_for_exit and isinstance(snip, dict) and snip:
                c["snip_mask"] = snip
                if exit_i == 0 and rnd <= 2:
                    for layer in ['conv1', 'layers.0.0.conv2']:
                        if layer in snip:
                            idx = snip[layer][:8] if len(snip[layer]) > 8 else snip[layer]
                            print(f"[MASK->CLIENT] exit={exit_i} {layer}: idx={idx}...({len(snip[layer])}ch)")
            else:
                c.pop("snip_mask", None)

            if bn_due:
                c["need_bn_recal"]    = True
                c["bn_calib_source"]  = getattr(self, "bn_calib_source", "val")
                c["bn_calib_batches"] = int(getattr(self, "bn_calib_batches", 540))
                consumed.add(client.cid)
            else:
                c.pop("need_bn_recal", None)
                c.pop("bn_calib_source", None)
                c.pop("bn_calib_batches", None)

            if send_full:
                local_keys = self.exit_full_sd_keys[exit_i]
                local_weights = self._get_full_exit_weights(exit_i, getattr(self, "_last_global_params", parameters))
                keyset_kind = "full"
            else:
                local_keys = self.exit_local_sd_keys[exit_i]
                local_weights = self.get_personalized_exit_weights(exit_i, getattr(self, "_last_global_params", parameters))
                keyset_kind = "train"

            self._client_prev_exit[client.cid] = exit_i

            if use_snip_for_exit:
                c["snip_dense"] = "1"
            else:
                c.pop("snip_dense", None)


            self._sent_weights_cache[client.cid] = [np.asarray(w) for w in local_weights]

            fitins.parameters = weights_to_parameters(local_weights)
            c["keys_prog"] = local_keys
            c["lid_hint"]  = exit_i
            c["keyset_kind"] = keyset_kind

            fitins.config  = c

            patched.append((client, fitins))

        if do_all:
            self._bn_recal_next.clear()
        else:
            self._bn_recal_next.difference_update(consumed)


        return patched
