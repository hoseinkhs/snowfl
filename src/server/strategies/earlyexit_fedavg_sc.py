import logging
import copy
import inspect
from collections import defaultdict
from typing import Dict, Optional, Tuple, List

import numpy as np
import torch
from flwr.server.strategy import FedAvg as FlowerFedAvg
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    Parameters,
    Scalar,
    FitRes,
    FitIns,
    parameters_to_weights,
    weights_to_parameters,
)
import hashlib
from src.utils import get_func_from_config
from src.server.strategies.utils import (
    aggregate_inplace_early_exit,
    aggregate_inplace_early_exit_fedsparseadam,
)

logger = logging.getLogger(__name__)

BN_BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def _is_bn_buffer(name: str) -> bool:
    return any(name.endswith(sfx) for sfx in BN_BUFFER_SUFFIXES)

def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)

class EarlyExitFedAvgSC(FlowerFedAvg):
    def __init__(
        self,
        ckp,
        client_valuation,
        *args,
        aggregation="fedavg",
        aggregation_args=None,
        **kwargs,
    ):
        for _k in (
            'runtime_owen_schedule', 'owen_agg_warmup',
            'bn_bootstrap', 'bn_sync_every', 'bn_on_regroup',
            'bn_calib_source', 'bn_calib_batches',
            'per_exit_floor_scale', 'owen_clip_floor', 'owen_clip_ceil',
            'owen_value_amplify',
        ):
            kwargs.pop(_k, None)
        self.server_bn_recal = bool(kwargs.pop('server_bn_recal', False))
        super().__init__(*args, **kwargs)
        self.ckp = ckp
        self.config = ckp.config
        self.client_valuation = client_valuation

        self.net_config = self.config.models.net
        arch_fn = get_func_from_config(self.net_config)
        global_net = arch_fn(device="cpu", **self.net_config.args)

        self.all_sd_keys: List[str] = list(global_net.all_state_dict_keys)
        self.global_sd_keys: List[str] = list(global_net.trainable_state_dict_keys)
        self.global_sd_shapes = {k: tuple(v.shape) for k, v in global_net.state_dict().items()}

        self.blks_to_exit: List[int] = list(global_net.blks_to_exit)
        self.no_of_exits: int = len(self.blks_to_exit)
        logger.info(f"[EE-FedAvg] blks_to_exit = {self.blks_to_exit} (no_of_exits={self.no_of_exits})")

        try:
            total_blocks = sum(len(s) for s in getattr(global_net, "layers", []))
            last_block = total_blocks - 1 if total_blocks > 0 else 0
        except Exception:
            last_block = max(self.blks_to_exit) if self.blks_to_exit else 0

        self._resolved_blks = []
        for b in self.blks_to_exit:
            if int(b) < 0:
                self._resolved_blks.append(last_block)
            else:
                self._resolved_blks.append(int(b))
        logger.info(f"[EE-FedAvg] Resolved blks_to_exit: {self.blks_to_exit} -> {self._resolved_blks} (last_block={last_block})")

        try:
            self._exits_collocated: bool = len({int(x) for x in self.blks_to_exit}) == 1
        except Exception:
            self._exits_collocated = False
        logger.info("[EE-FedAvg] exits_collocated=%s", self._exits_collocated)

        gsd = global_net.state_dict()
        self._initial_full_weights:  List[np.ndarray] = [gsd[k].detach().cpu().numpy() for k in self.all_sd_keys]
        self._initial_trainable_weights: List[np.ndarray] = [gsd[k].detach().cpu().numpy() for k in self.global_sd_keys]

        app_args = getattr(self.config.app, "args", None)
        training_loss_mode = str(getattr(app_args, "training_loss", "exclusive")).lower() if app_args else "exclusive"
        self._inclusive_mode = (training_loss_mode == "inclusive")

        self.exit_local_sd_keys: Dict[int, List[str]] = {}
        self.exit_full_sd_keys:  Dict[int, List[str]] = {}

        def _is_bn_buffer(name: str) -> bool:
            return name.endswith("running_mean") or name.endswith("running_var") or name.endswith("num_batches_tracked")

        for exit_i in range(self.no_of_exits):
            args_i = copy.deepcopy(self.net_config.args)
            blk_to_exit = self._resolved_blks[exit_i]
            args_i["depth"]        = blk_to_exit + 1
            args_i["blks_to_exit"] = self._resolved_blks[: exit_i + 1]
            args_i["no_of_exits"]  = exit_i + 1
            args_i["last_exit_only"] = False

            local_net = arch_fn(device="cpu", **args_i)

            k_all_tr = [k for k in local_net.trainable_state_dict_keys if k in self.global_sd_keys]

            if self._inclusive_mode:
                head_prefixes = [f"exit_heads.{j}." for j in range(exit_i + 1)]
                def _keep_trainable(k: str) -> bool:
                    return (not k.startswith("exit_heads.")) or any(k.startswith(hp) for hp in head_prefixes)
            else:
                head_prefix = f"exit_heads.{exit_i}."
                def _keep_trainable(k: str) -> bool:
                    return (not k.startswith("exit_heads.")) or k.startswith(head_prefix)

            train_keys = [k for k in k_all_tr if _keep_trainable(k)]
            self.exit_local_sd_keys[exit_i] = train_keys

            sd_all_local = list(local_net.state_dict().keys())
            def _keep_full(k: str) -> bool:
                return _keep_trainable(k) or _is_bn_buffer(k)

            full_keys = [k for k in sd_all_local if _keep_full(k) and (k in self.all_sd_keys)]
            self.exit_full_sd_keys[exit_i] = full_keys

            logger.info(
                f"[EE-FedAvg] exit {exit_i}: #trainable={len(train_keys)} #full={len(full_keys)} | "
                f"tail={train_keys[-3:] if len(train_keys)>=3 else train_keys}"
            )

        self.no_of_clients = self.config.simulation.num_clients
        self.clients_exit: Dict[str, int] = {}
        for i in range(self.no_of_clients):
            if getattr(self.config.app.args, "mode", "multi_tier") == "maximum":
                max_exit = self.no_of_exits - 1
            else:
                max_exit = i % self.no_of_exits
            self.clients_exit[str(i)] = max_exit
        _tp_env = __import__("os").environ.get("SNOWFL_TIER_PROPS", "").strip()
        if _tp_env and getattr(self.config.app.args, "mode", "multi_tier") != "maximum":
            _tp = [float(x) for x in _tp_env.split(",")]
            if len(_tp) != int(self.no_of_exits) or min(_tp) < 0 or sum(_tp) <= 0:
                raise ValueError(f"SNOWFL_TIER_PROPS={_tp_env!r} needs {self.no_of_exits} non-negative values")
            _tp = [p / sum(_tp) for p in _tp]
            _n = int(self.no_of_clients)
            _cnt = [int(np.floor(p * _n)) for p in _tp]
            _frac = sorted(range(len(_tp)), key=lambda e: -((_tp[e] * _n) - np.floor(_tp[e] * _n)))
            for e in _frac[: _n - sum(_cnt)]:
                _cnt[e] += 1
            _cid = 0
            for e, c in enumerate(_cnt):
                for _ in range(c):
                    self.clients_exit[str(_cid)] = int(e); _cid += 1
            self.tier_props = list(_tp)
            logger.info(f"[TIER-PROPS] initial exit counts (shallow->deep) = {_cnt} from props={[round(p,3) for p in _tp]}")

        self.aggregation = aggregation
        self.aggregation_args = aggregation_args or {}
        assert self.aggregation in ["fedavg", "fedadam"]
        if self.aggregation == "fedadam":
            for req in ["beta_1", "beta_2", "tau", "eta"]:
                assert req in self.aggregation_args, f"Missing {req} in aggregation_args"
            self.m_t: Dict[str, np.ndarray] = {k: np.zeros_like(gsd[k].detach().cpu().numpy()) for k in self.global_sd_keys}
            self.v_t: Dict[str, np.ndarray] = {k: np.zeros_like(gsd[k].detach().cpu().numpy()) for k in self.global_sd_keys}

        self.eval_prefers_full_exit_subset: bool = True

    def _wire_to_full_sd(self, parameters: Parameters, where: str) -> Dict[str, np.ndarray]:
        wire = parameters_to_weights(parameters)

        if len(wire) == len(self.all_sd_keys):
            return dict(zip(self.all_sd_keys, wire))

        if len(wire) == len(self.global_sd_keys):
            full = {}
            init_full = dict(zip(self.all_sd_keys, self._initial_full_weights))
            for k in self.all_sd_keys:
                if _is_bn_buffer(k):
                    full[k] = init_full[k]
            full.update(dict(zip(self.global_sd_keys, wire)))

            cached_bn = getattr(self, '_calibrated_bn_buffers', None)
            if cached_bn:
                for k, v in cached_bn.items():
                    if k in full:
                        full[k] = v.numpy() if hasattr(v, 'numpy') else np.asarray(v)

            return full

        logger.warning(
            "Len mismatch in %s: expected %d (full) or %d (trainable) but got %d. Using initial full template.",
            where, len(self.all_sd_keys), len(self.global_sd_keys), len(wire),
        )
        return dict(zip(self.all_sd_keys, self._initial_full_weights))

    def _wire_to_global_sd(self, parameters: Parameters, where: str) -> Dict[str, np.ndarray]:
        wire = parameters_to_weights(parameters)

        if len(wire) == len(self.global_sd_keys):
            return dict(zip(self.global_sd_keys, wire))

        if len(wire) == len(self.all_sd_keys):
            full = dict(zip(self.all_sd_keys, wire))
            return {k: full[k] for k in self.global_sd_keys}

        logger.warning(
            "Len mismatch in %s: expected %d (trainable) or %d (full) but got %d. Using initial trainable template.",
            where, len(self.global_sd_keys), len(self.all_sd_keys), len(wire),
        )
        return dict(zip(self.global_sd_keys, self._initial_trainable_weights))

    def _server_bn_recalibrate(self, parameters: Parameters, rnd: int) -> Parameters:
        try:
            data_config = self.ckp.config.data
            data_class = get_func_from_config(data_config)
            dataset = data_class(self.ckp, **data_config.args)
            val_loader = dataset.get_dataloader(
                data_pool="server",
                partition="val",
                batch_size=64,
                augment=False,
                num_workers=0,
            )
        except Exception as e:
            logger.debug(f"[EE-FedAvg][BN] No val loader: {e}")
            return parameters

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)
        model = arch_fn(device="cpu", **net_args)

        wire = parameters_to_weights(parameters)
        if len(wire) == len(self.all_sd_keys):
            sd = dict(zip(self.all_sd_keys, wire))
        else:
            sd = dict(zip(self.global_sd_keys, wire))
            full_sd = model.state_dict()
            for k, v in sd.items():
                if k in full_sd:
                    t = torch.from_numpy(np.asarray(v))
                    if list(t.shape) == list(full_sd[k].shape):
                        full_sd[k] = t
            sd = {k: v.numpy() if torch.is_tensor(v) else v for k, v in full_sd.items()}

        state = {}
        for k, v in sd.items():
            t = torch.from_numpy(np.asarray(v)) if not torch.is_tensor(v) else v
            state[k] = t
        model.load_state_dict(state, strict=False)

        model.train()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        n_batches = 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                if images.size(1) == 1:
                    images = images.expand(-1, 3, -1, -1)
                _ = model(images)
                n_batches += 1
                if n_batches >= 100:
                    break

        logger.info(f"[EE-FedAvg][BN] Recalibrated on {n_batches} batches")

        model = model.cpu()
        new_sd = model.state_dict()
        out_list = [new_sd[k].numpy() for k in self.all_sd_keys]

        return weights_to_parameters(out_list)

    def _owen_biased_sample(self, client_manager, sample_size, owen_values, rnd):
        import os as _o, random as _r, math as _m
        pool = list(client_manager.all().values())
        if _o.environ.get("SNOWFL_SELECT_GENERIC", "0") == "1":
            _r.shuffle(pool)
        if len(pool) <= sample_size:
            return pool
        if not hasattr(self, "_owen_seen_count"):
            self._owen_seen_count = {}
        if not hasattr(self, "_owen_last_seen"):
            self._owen_last_seen = {}
        eps = float(_o.environ.get("SNOWFL_OWEN_SELECT_EPS", "0.3") or "0.3")
        n_explore = max(1, int(round(sample_size * eps)))
        n_exploit = max(0, sample_size - n_explore)
        _ucb_c = float(_o.environ.get("SNOWFL_OWEN_UCB_C", "0.0") or "0.0")
        _unval_default = 1.0
        if _o.environ.get("SNOWFL_OWEN_VAL_UTIL", "") == "1" and owen_values:
            _sv = sorted(float(x) for x in owen_values.values())
            _unval_default = float(_sv[len(_sv) // 2])
        def _score(c):
            v = float(owen_values.get(c.cid, _unval_default))
            if _ucb_c > 0.0:
                v += _ucb_c * _m.sqrt(_m.log(rnd + 1.0) / (self._owen_seen_count.get(c.cid, 0) + 1.0))
            return v
        ranked = sorted(pool, key=_score, reverse=True)
        if (_o.environ.get("SNOWFL_OWEN_EXPLOIT_PEREXIT", "0") == "1"
                or _o.environ.get("SNOWFL_OWEN_UNIVERSAL", "0") == "1") and n_exploit > 0 \
                and int(getattr(self, "no_of_exits", 0) or 0) > 1:
            _noe = int(self.no_of_exits)
            _buckets = [[] for _ in range(_noe)]
            _reassign_pe = _o.environ.get("SNOWFL_OWEN_REASSIGN", "0") == "1"
            _cex_pe = getattr(self, "clients_exit", {}) or {}
            def _tier_pe(_cid):
                if _reassign_pe:
                    _e = _cex_pe.get(str(_cid), None)
                    if _e is not None and 0 <= int(_e) < _noe:
                        return int(_e)
                return int(_cid) % _noe
            for c in ranked:
                _buckets[_tier_pe(c.cid)].append(c)
            exploit = []
            _bi = (int(rnd) % _noe) if _o.environ.get("SNOWFL_OWEN_PEREXIT_ROTATE", "0") == "1" else 0
            while len(exploit) < n_exploit and any(_buckets):
                if _buckets[_bi % _noe]:
                    exploit.append(_buckets[_bi % _noe].pop(0))
                _bi += 1
            try:
                _pe = [sum(1 for c in exploit if _tier_pe(c.cid) == _e) for _e in range(_noe)]
                print(f"[OWEN-EXPLOIT-PEREXIT] balanced {len(exploit)}/{n_exploit} exploit slots across "
                      f"{_noe} exits -> per-exit counts={_pe} (deep-skewed before)")
            except Exception:
                pass
        else:
            exploit = ranked[:n_exploit]
        _ex = {c.cid for c in exploit}
        _age_cap = int(float(_o.environ.get("SNOWFL_OWEN_AGE_CAP", "0") or "0"))
        _forced = []
        if _age_cap > 0 and n_exploit > 0:
            _stale = [c for c in pool if c.cid not in _ex
                      and (rnd - self._owen_last_seen.get(c.cid, 0)) > _age_cap]
            _stale.sort(key=lambda c: self._owen_last_seen.get(c.cid, 0))
            _forced = _stale[:n_exploit]
            if _forced:
                exploit = exploit[:n_exploit - len(_forced)] + _forced
                _ex = {c.cid for c in exploit}
        rest = [c for c in pool if c.cid not in _ex]
        _r.shuffle(rest)
        rest.sort(key=lambda c: self._owen_seen_count.get(c.cid, 0))
        explore = rest[:n_explore]
        sel = exploit + explore
        self._owen_prev_last_seen = dict(self._owen_last_seen)
        for c in sel:
            self._owen_seen_count[c.cid] = self._owen_seen_count.get(c.cid, 0) + 1
            self._owen_last_seen[c.cid] = rnd
        try:
            _tv = max((float(owen_values.get(c.cid, 0.0)) for c in exploit), default=0.0)
            _t0 = float(owen_values.get(exploit[0].cid, 0.0)) if exploit else 0.0
            print(f"[OWEN-SELECT] rnd={rnd}: exploit={len(exploit)}(top_val={_tv:.3f} slot0={_t0:.3f}) "
                  f"explore_least_seen={len(explore)} forced_stale={len(_forced)} "
                  f"ucb_c={_ucb_c:.2f} age_cap={_age_cap} eps={eps:.2f} pool={len(pool)}")
        except Exception:
            pass
        return sel

    def _deep_cover_lid_of(self, cid) -> int:
        _dlid = max(0, int(self.no_of_exits) - 1)
        try:
            if str(getattr(self.config.app.args, "mode", "multi_tier")).lower() == "maximum":
                return _dlid
        except Exception:
            pass
        if __import__("os").environ.get("SNOWFL_OWEN_REASSIGN", "0") == "1":
            _e = self.clients_exit.get(str(cid), None)
            if _e is not None and 0 <= int(_e) < max(1, self.no_of_exits):
                return int(_e)
        return int(cid) % max(1, self.no_of_exits)

    def _apply_deep_cover_floor(self, clients, client_manager, rnd):
        import os as _o
        from collections import Counter as _Counter
        try:
            _deep_min = int(_o.environ.get("SNOWFL_DEEP_COVER_MIN", "0"))
        except Exception:
            _deep_min = 0
        if _deep_min <= 0 or int(getattr(self, "no_of_exits", 0) or 0) <= 1:
            return clients

        _dlid = self.no_of_exits - 1
        _lid_of = self._deep_cover_lid_of
        _have = [c for c in clients if _lid_of(c.cid) == _dlid]
        _need = _deep_min - len(_have)
        if _need <= 0:
            return clients

        if _o.environ.get("SNOWFL_DEEP_COVER_LEGACY", "0") == "1":
            try:
                _all = list(client_manager.all().values())
                _picked = set(id(c) for c in clients)
                _pool = sorted([c for c in _all if _lid_of(c.cid) == _dlid and id(c) not in _picked],
                               key=lambda c: int(c.cid))
                _add = _pool[:_need]
                if _add:
                    _nondeep = sorted([c for c in clients if _lid_of(c.cid) != _dlid],
                                      key=lambda c: int(c.cid))
                    _keep = _nondeep[:max(0, len(clients) - len(_have) - len(_add))]
                    clients = _keep + _have + _add
                    logger.info("[DEEP-COVER][LEGACY][rnd %d] forced +%d deepest-exit e%d client(s) "
                                "(had %d, min %d) -> sample=%d", rnd, len(_add), _dlid,
                                len(_have), _deep_min, len(clients))
            except Exception as _e:
                logger.warning("[DEEP-COVER][rnd %d] floor failed: %s", rnd, _e)
            return clients

        try:
            if not hasattr(self, "_owen_seen_count"):
                self._owen_seen_count = {}
            if not hasattr(self, "_owen_last_seen"):
                self._owen_last_seen = {}
            _sc, _ls = self._owen_seen_count, self._owen_last_seen
            _prev_ls = getattr(self, "_owen_prev_last_seen", {}) or {}
            _ov = getattr(self, "_owen_values", None) or {}
            _owen_stamped = any(_ls.get(c.cid, -1) == rnd for c in clients)
            _unval = 0.0
            if _ov:
                _sv = sorted(float(x) for x in _ov.values())
                _unval = float(_sv[len(_sv) // 2])

            _all = list(client_manager.all().values())
            _picked = set(id(c) for c in clients)
            _pool = [c for c in _all if _lid_of(c.cid) == _dlid and id(c) not in _picked]
            _pool.sort(key=lambda c: (int(_ls.get(c.cid, 0)), int(_sc.get(c.cid, 0)), int(c.cid)))

            _nondeep = [c for c in clients if _lid_of(c.cid) != _dlid]
            _add = _pool[:max(0, min(_need, len(_nondeep)))]
            if not _add:
                return clients

            _pool_nd = list(_nondeep)
            _evicted = []
            for _ in range(len(_add)):
                if not _pool_nd:
                    break
                _cnt = _Counter(_lid_of(c.cid) for c in _pool_nd)
                _maxn = max(_cnt.values())
                _cands = [c for c in _pool_nd if _cnt[_lid_of(c.cid)] == _maxn]
                _cands.sort(key=lambda c: (float(_ov.get(c.cid, _unval)),
                                           -int(_sc.get(c.cid, 0)), int(c.cid)))
                _victim = _cands[0]
                _pool_nd.remove(_victim)
                _evicted.append(_victim)

            _keep = [c for c in _nondeep if id(c) not in {id(x) for x in _evicted}]
            clients = _keep + _have + _add

            if _owen_stamped:
                for c in _evicted:
                    _sc[c.cid] = max(0, int(_sc.get(c.cid, 1)) - 1)
                    _ls[c.cid] = int(_prev_ls.get(c.cid, 0))
                for c in _add:
                    _sc[c.cid] = int(_sc.get(c.cid, 0)) + 1
                    _ls[c.cid] = int(rnd)
            else:
                for c in clients:
                    _sc[c.cid] = int(_sc.get(c.cid, 0)) + 1
                    _ls[c.cid] = int(rnd)

            logger.info("[DEEP-COVER][rnd %d] forced +%d deepest-exit e%d client(s) (had %d, min %d) "
                        "-> sample=%d | forced_lru=%s evicted=%s", rnd, len(_add), _dlid,
                        len(_have), _deep_min, len(clients),
                        [c.cid for c in _add], [c.cid for c in _evicted])
        except Exception as _e:
            logger.warning("[DEEP-COVER][rnd %d] floor failed: %s", rnd, _e)
        return clients

    def configure_fit(
        self, rnd: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(rnd)

        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        _ov_sel = getattr(self, "_owen_values", None)
        if __import__("os").environ.get("SNOWFL_OWEN_SELECT", "0") == "1" and _ov_sel:
            clients = self._owen_biased_sample(client_manager, sample_size, _ov_sel, rnd)
        elif __import__("os").environ.get("SNOWFL_SELECT_GENERIC", "0") == "1":
            if not getattr(self, "_select_generic_banner", False):
                self._select_generic_banner = True
                logger.info("[SELECT-GENERIC] ON: SNOWFL's selection machinery with constant (no-valuation) scores; "
                            f"deep_cover_min={__import__('os').environ.get('SNOWFL_DEEP_COVER_MIN', '0')}")
            clients = self._owen_biased_sample(client_manager, sample_size, {}, rnd)
        else:
            clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)

        clients = self._apply_deep_cover_floor(clients, client_manager, rnd)

        full_sd = self._wire_to_full_sd(parameters, where="configure_fit")
        global_trainable = {k: full_sd[k] for k in self.global_sd_keys}

        def _client_lid(cid: str) -> int:
            try:
                app_mode = getattr(self.config.app.args, "mode", "multi_tier")
            except Exception:
                app_mode = "multi_tier"
            if str(app_mode).lower() == "maximum":
                return max(0, self.no_of_exits - 1)
            if __import__("os").environ.get("SNOWFL_OWEN_REASSIGN", "0") == "1":
                _e = self.clients_exit.get(str(cid), None)
                if _e is not None and 0 <= int(_e) < max(1, self.no_of_exits):
                    return int(_e)
            return int(cid) % max(1, self.no_of_exits)

        client_instructions: List[Tuple[ClientProxy, FitIns]] = []
        for client in clients:
            exit_i = _client_lid(client.cid)
            self.clients_exit[client.cid] = exit_i

            local_keys    = self.exit_local_sd_keys[exit_i]
            local_weights = [global_trainable[k] for k in local_keys]

            cfg = dict(config)
            cfg["keys_prog"] = local_keys
            cfg["lid_hint"]  = exit_i

            sig = hashlib.sha1("|".join(local_keys).encode()).hexdigest()[:10]
            logger.debug(
                "[server] send cid=%s exit=%d len=%d order_sig=%s",
                client.cid, exit_i, len(local_weights), sig
            )
            client_instructions.append((client, FitIns(weights_to_parameters(local_weights), cfg)))

        try:
            from collections import Counter
            cnt = Counter(_client_lid(c.cid) for c in clients)
            _deep_lid_log = max(0, self.no_of_exits - 1)
            _deep_n = cnt.get(_deep_lid_log, 0)
            logger.info("[EE-FedAvg][cfg][rnd %d] sampled per-exit: %s  (deepest e%d=%d clients)",
                        rnd, sorted(cnt.items()), _deep_lid_log, _deep_n)
            if _deep_n == 0:
                logger.warning("[DEEP-COVER][rnd %d] ZERO clients train the deepest exit e%d this round "
                               "-> deep-exit crash risk (set SNOWFL_DEEP_COVER_MIN>=1 to prevent)",
                               rnd, _deep_lid_log)
        except Exception:
            pass

        return client_instructions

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

        full_sd_cur = self._wire_to_full_sd(current_parameters, where="aggregate_fit")
        global_trainable_np = {k: full_sd_cur[k] for k in self.global_sd_keys}
        global_trainable = {k: torch.from_numpy(v).cpu() for k, v in global_trainable_np.items()}

        clients_local_sd_keys: Dict[str, List[str]] = {}
        used = 0
        for client, fit_res in results:
            n = len(parameters_to_weights(fit_res.parameters))
            lid_from_client = fit_res.metrics.get("lid", None) if fit_res.metrics else None
            try:
                lid = int(lid_from_client) if lid_from_client is not None else self.clients_exit[client.cid]
            except Exception:
                lid = self.clients_exit.get(client.cid, 0)

            keys = self.exit_local_sd_keys.get(lid, [])
            if n != len(keys):
                cand = [e for e, kk in self.exit_local_sd_keys.items() if len(kk) == n]
                if cand:
                    lid = cand[0]
                    keys = self.exit_local_sd_keys[lid]
                else:
                    logger.error(
                        f"[EE-FedAvg][rnd {rnd}] payload len {n} matches no exit keyset "
                        f"(cid={client.cid}, reported_lid={lid_from_client}). Skipping client."
                    )
                    continue
            clients_local_sd_keys[client.cid] = keys
            used += 1

        if used == 0:
            logger.error(f"[EE-FedAvg][rnd {rnd}] No usable client updates after keyset matching")
            out_list = [full_sd_cur[k] for k in self.all_sd_keys]
            return weights_to_parameters(out_list), {}

        if self.aggregation == "fedavg":
            agg_list = aggregate_inplace_early_exit(global_trainable, clients_local_sd_keys, results)
            aggregated = dict(zip(self.global_sd_keys, agg_list))
        else:
            beta_1 = self.aggregation_args["beta_1"]
            beta_2 = self.aggregation_args["beta_2"]
            tau = self.aggregation_args["tau"]
            eta = self.aggregation_args["eta"]
            agg_list = aggregate_inplace_early_exit_fedsparseadam(
                global_trainable, clients_local_sd_keys, results, self.m_t, self.v_t, beta_1, beta_2, tau, eta
            )
            aggregated = dict(zip(self.global_sd_keys, agg_list))

        merged_full: Dict[str, np.ndarray] = {k: full_sd_cur[k] for k in self.all_sd_keys}
        for k, v in aggregated.items():
            if k in merged_full:
                merged_full[k] = _to_numpy(v)

        out_list = [merged_full[k] for k in self.all_sd_keys]
        out_params = weights_to_parameters(out_list)

        try:
            if getattr(self, 'server_bn_recal', False):
                out_params = self._server_bn_recalibrate(out_params, rnd)
        except Exception as e:
            logger.warning(f"[EE-FedAvg][rnd {rnd}] BN recalibration failed: {e}")

        train_summary = defaultdict(list)
        for _, fit_res in results:
            if fit_res.metrics:
                for m, v in fit_res.metrics.items():
                    train_summary[m].append(v)
        for k, v in train_summary.items():
            try:
                numeric_v = [x for x in v if isinstance(x, (int, float, np.number))]
                if numeric_v:
                    self.ckp.log({f"mean_{k}": np.mean(numeric_v)}, step=rnd, commit=False)
            except (TypeError, ValueError):
                pass

        return out_params, {}

    def configure_evaluate(
        self, rnd: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        config = {}
        if self.on_evaluate_config_fn is not None:
            config = self.on_evaluate_config_fn(rnd)
        config = dict(config)
        config["keys_prog"] = self.all_sd_keys
        evaluate_ins = EvaluateIns(parameters, config)

        if rnd >= 0:
            sample_size, min_num_clients = self.num_evaluation_clients(client_manager.num_available())
            clients = client_manager.sample(
                num_clients=sample_size, min_num_clients=min_num_clients, all_available=True
            )
        else:
            clients = list(client_manager.all().values())

        return [(client, evaluate_ins) for client in clients]

    def evaluate(self, parameters: Parameters, partition: str = "test"):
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

        full_sd = self._wire_to_full_sd(parameters, where="evaluate")

        logs = {}
        per_exit_losses, per_exit_accs = [], []

        for exit_i in range(self.no_of_exits):
            local_keys   = self.exit_full_sd_keys[exit_i]
            blk_to_exit  = self._resolved_blks[exit_i]
            local_weights = [full_sd[k] for k in local_keys]

            res = self.eval_fn(local_weights, partition, exit_i, blk_to_exit, local_keys)
            if res is None:
                continue

            loss_i, metrics_i = res

            if isinstance(metrics_i, dict):
                logs.update(metrics_i)

            lk = f"centralized_{partition}_exit{exit_i}_loss"
            ak = f"centralized_{partition}_exit{exit_i}_acc"

            logs.setdefault(lk, float(loss_i))
            per_exit_losses.append(float(logs[lk]))
            if ak in logs:
                per_exit_accs.append(float(logs[ak]))

        if per_exit_losses:
            logs[f"centralized_{partition}_exit_all_loss"] = float(np.mean(per_exit_losses))
        if per_exit_accs:
            logs[f"centralized_{partition}_exit_all_acc"]  = float(np.mean(per_exit_accs))

        return logs.get(f"centralized_{partition}_exit_all_loss", 0.0), logs
