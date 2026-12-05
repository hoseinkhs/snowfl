from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
from flwr.common import (
    Parameters, FitRes, Scalar,
    parameters_to_weights, weights_to_parameters,
)
from flwr.server.client_proxy import ClientProxy

from .heterofl_fedavg import HeteroFLFedAvg

logger = logging.getLogger(__name__)


class FjORDFedAvg(HeteroFLFedAvg):
    _DEFAULT_PS = [0.125, 0.25, 0.5, 1.0]

    def __init__(self, *args, **kwargs):
        self._fjord_know_distill = bool(kwargs.pop("know_distill", True))
        self._fjord_structural = bool(kwargs.pop("fjord_structural", True))
        self._fjord_ps_override = kwargs.pop("p_s", None)

        for _k in (
            'runtime_owen_schedule', 'owen_agg_warmup',
            'bn_bootstrap', 'bn_sync_every', 'bn_on_regroup',
            'bn_calib_source', 'bn_calib_batches',
            'per_exit_floor_scale', 'owen_clip_floor', 'owen_clip_ceil',
            'owen_value_amplify',
        ):
            kwargs.pop(_k, None)

        super().__init__(*args, **kwargs)

        if self._fjord_ps_override is not None:
            try:
                self._fjord_ps = sorted({float(w) for w in self._fjord_ps_override})
            except Exception:
                self._fjord_ps = list(self._DEFAULT_PS)
        else:
            try:
                self._fjord_ps = sorted({float(w) for w in self.width_scaling})
            except Exception:
                self._fjord_ps = list(self._DEFAULT_PS)
        if not self._fjord_ps:
            self._fjord_ps = list(self._DEFAULT_PS)

        logger.info(
            f"[FjORD] FAITHFUL ordered-dropout strategy. "
            f"p_s={self._fjord_ps} know_distill={self._fjord_know_distill} "
            f"width_scaling={list(self.width_scaling)} (NO per-round tier swap)"
        )

    def configure_fit(self, rnd: int, parameters: Parameters, client_manager):
        base = super().configure_fit(rnd, parameters, client_manager)
        if not base:
            return base

        _deepest = _full_keys = _full_params = None
        if not self._fjord_structural:
            _counts = {int(_e): len(_k) for _e, _k in self.exit_full_sd_keys.items()}
            if len(set(_counts.values())) > 1:
                raise RuntimeError(
                    f"[FjORD][KEYSET-DESYNC] deepest-keyset OD routing requires ONE shared "
                    f"keyset across tiers, but per-tier key COUNTS differ: {_counts}. That is "
                    f"depth heterogeneity, not width -- routing all clients to the deepest "
                    f"tier's keyset would desync every shallower tier (the ViT fjord/hetero "
                    f"failure). Use server.strategy.args.fjord_structural=True (the faithful, "
                    f"default path) for this model."
                )
        try:
            from flwr.common import weights_to_parameters as _w2p
            _deepest = max(self.exit_full_sd_keys.keys())
            _full_keys = list(self.exit_full_sd_keys[_deepest])
            _full_params = _w2p(
                self._get_full_exit_weights(_deepest, self._last_global_params))
            if rnd <= 2:
                logger.info(
                    f"[FjORD][rnd {rnd}] routing ALL clients -> deepest exit "
                    f"{_deepest} keyset ({len(_full_keys)} keys) for coherent "
                    f"single-shared-model averaging (collocated-head fix)")
        except Exception as _e:
            logger.warning(
                f"[FjORD] deepest-keyset routing unavailable ({_e}); "
                f"falling back to per-tier keyset")

        patched = []
        for client, fitins in base:
            tier = int(self.clients_exit.get(client.cid, 0))
            try:
                max_p = float(self.width_scaling[tier])
            except Exception:
                max_p = 1.0

            c = dict(fitins.config or {})
            c.pop("snip_mask", None)
            c["max_p"] = max_p
            c["p_s"] = list(self._fjord_ps)
            c["know_distill"] = bool(self._fjord_know_distill)
            if not self._fjord_structural:
                c["send_full_local_state"] = True
                c["keyset_kind"] = "full"
                if _full_keys is not None:
                    c["keys_prog"] = list(_full_keys)
                    c["lid_hint"] = int(_deepest)
                    fitins.parameters = _full_params
            fitins.config = c
            patched.append((client, fitins))

        if rnd <= 3 or rnd % 25 == 0:
            from collections import Counter
            ctr = Counter(int(self.clients_exit.get(cl.cid, 0)) for cl, _ in base)
            logger.info(f"[FjORD][rnd {rnd}] native-tier distribution (fixed): {dict(ctr)} "
                        f"know_distill={self._fjord_know_distill}")
        return patched

    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
        current_parameters: Parameters = None,
        server=None,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if getattr(self, "_fjord_structural", False):
            return super().aggregate_fit(rnd, results, failures, current_parameters, server)
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        full_params = self._ensure_full_global()
        full_list = parameters_to_weights(full_params)
        full_sd = {k: np.asarray(v) for k, v in zip(self._all_full_keys, full_list)}

        acc = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}
        cnt = {k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()}

        cover_by_tier: Dict[int, int] = {}

        for client, fit_res in results:
            local_list = parameters_to_weights(fit_res.parameters)
            n = len(local_list)
            metrics = fit_res.metrics or {}

            lid_default = self.clients_exit.get(client.cid, 0)
            lid, local_keys, _reason = self._choose_keyset(
                n, lid_default, local_list, metrics.get("key_sig"),
                metrics.get("keyset_kind"),
            )
            w_i = float(getattr(fit_res, "num_examples", 1.0))

            tier = int(self.clients_exit.get(client.cid, lid_default))
            cover_by_tier[tier] = cover_by_tier.get(tier, 0) + 1
            masks = self._level_idx[tier] if 0 <= tier < len(self._level_idx) else None

            for k, arr in zip(local_keys, local_list):
                if k not in full_sd:
                    continue
                g_arr = full_sd[k]
                c_arr = np.asarray(arr)
                if not np.issubdtype(g_arr.dtype, np.floating):
                    continue
                if g_arr.ndim != c_arr.ndim:
                    continue

                m = masks.get(k) if masks is not None else None
                if m is not None and g_arr.ndim >= 1:
                    bm = m.numpy() if hasattr(m, "numpy") else np.asarray(m, dtype=bool)
                    if bm.shape == g_arr.shape == c_arr.shape:
                        use = bm & np.isfinite(c_arr)
                        if np.any(use):
                            acc[k][use] += w_i * c_arr[use].astype(np.float32)
                            cnt[k][use] += w_i
                        continue

                min_shape = tuple(min(gs, cs) for gs, cs in zip(g_arr.shape, c_arr.shape))
                if any(s == 0 for s in min_shape):
                    continue
                region = tuple(slice(0, s) for s in min_shape)
                c_region = c_arr[region]
                if not np.all(np.isfinite(c_region)):
                    continue
                acc[k][region] += w_i * c_region.astype(np.float32)
                cnt[k][region] += w_i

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

        try:
            import re as _re
            _head_idxs = sorted({
                int(m.group(1))
                for k in full_sd
                for m in (_re.match(r"exit_heads\.(\d+)\.", k),)
                if m
            })
            if len(_head_idxs) > 1:
                _src = max(_head_idxs)
                _tied = 0
                for k in list(full_sd.keys()):
                    m = _re.match(r"exit_heads\.(\d+)\.(.+)", k)
                    if not m or int(m.group(1)) == _src:
                        continue
                    src_key = "exit_heads.%d.%s" % (_src, m.group(2))
                    if src_key in full_sd and full_sd[src_key].shape == full_sd[k].shape:
                        full_sd[k] = np.array(full_sd[src_key], copy=True)
                        _tied += 1
                if rnd <= 2:
                    logger.info(
                        f"[FjORD][rnd {rnd}] single-head tie: broadcast trained head "
                        f"exit_heads.{_src} -> {[i for i in _head_idxs if i != _src]} "
                        f"({_tied} tensors) so narrow exits read the TRAINED head")
        except Exception as _e:
            logger.warning(f"[FjORD] single-head tie skipped: {_e}")

        new_full_list = [full_sd[k] for k in self._all_full_keys]
        new_params = weights_to_parameters(new_full_list)
        self._last_global_params = new_params

        if rnd <= 2:
            logger.info(
                f"[FjORD][rnd {rnd}] nested-by-width aggregation: per-tier client "
                f"coverage {dict(sorted(cover_by_tier.items()))} "
                f"(widths={[float(w) for w in self.width_scaling]}); each prefix "
                f"region averaged only over clients whose tier covers it")

        train_summary: Dict[str, List[float]] = {}
        for _, fit_res in results:
            if not fit_res.metrics:
                continue
            for m_k, v in fit_res.metrics.items():
                try:
                    train_summary.setdefault(m_k, []).append(float(v))
                except (ValueError, TypeError):
                    pass
        metrics = {f"mean_{m_k}": float(np.mean(v)) for m_k, v in train_summary.items() if v}

        return new_params, metrics

    def _choose_keyset(self, n, lid_default, local_list, key_sig, key_kind):
        if not getattr(self, "_fjord_structural", False):
            try:
                deepest = max(self.exit_full_sd_keys.keys())
                ef = self.exit_full_sd_keys[deepest]
                if len(ef) == n:
                    return deepest, list(ef), "fjord:deepest-full(len ok)"
            except Exception:
                pass
        return super()._choose_keyset(n, lid_default, local_list, key_sig, key_kind)
