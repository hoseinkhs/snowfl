import torch
import numpy as np
import logging
from typing import Any, Dict, Iterable, List, Sequence, Optional
from flwr.common import weights_to_parameters

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

from src.server.strategies.valuations import ClientValuation

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def _summarize_delta_reason(cid, selector, local_list, current_weights, mapped_upd):
        if selector is None:
            return "no-selector"
        if len(selector) != len(local_list):
            return f"selector/payload-len-mismatch sel={len(selector)} pay={len(local_list)}"
        sel = list(selector)
        nones = sum(1 for t in mapped_upd if t is None)
        nnz   = 0
        maxabs= 0.0
        for j, gidx in enumerate(sel):
            if 0 <= gidx < len(current_weights) and mapped_upd[gidx] is not None:
                a = mapped_upd[gidx].abs()
                nnz += int(a.sum().item() > 0.0)
                maxabs = max(maxabs, float(a.max().item()))
        if nnz == 0:
            return f"all-zero-on-selected (sel={len(sel)} nones={nones} maxabs={maxabs:.3e})"
        return f"nonzero (sel={len(sel)} nnz={nnz} maxabs={maxabs:.3e})"


class OwenMC(ClientValuation):
    def __init__(
        self,
        similarity: str = "cosine",
        n_perm: int = 20,
        num_groups: int = 4,
        jitter: float = 1e-6,
        alpha: float = 0.30,
        ema_decay: float = 0.55,
        regroup_every: int = 3,
        beta0: float = 0.90,
        beta1: float = 1.40,
        temp0: float = 0.55,
        temp1: float = 0.35,
        gamma: float = 0.40,
        clip_min: float = 1e-3,
        lam: float = 0.10,
        sim_whiten: bool = True,
        projection_power: float = 0.5,
        magnitude_power: float = 1.0,
        log_hparams: bool = True,
        warmup_rounds: int = 0,
        min_stay_rounds: int = 5,
        regroup_freeze_after: int = 0,
        lam_schedule: str = "linear",
        gamma_schedule: str = "const",
        neutral_value: float = 1.0,
        normalize_round: bool = True,
        idle_ema: float = 0.0,
        strict_equal_groups: bool = True,
        map_best_to_deepest: bool = True,
        aggressive_mode: bool = False,
        intra_mix_eps: float = 0.05,
        use_target_in_shapley: bool = True,
        additive_utility: bool = False,
        *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.similarity = similarity.lower()
        if self.similarity not in {"cosine", "euclidean", "pearson"}:
            raise ValueError(f"Unknown similarity metric: {similarity}")
        self.aggressive_mode = bool(aggressive_mode)
        self.n_perm       = int(max(1, n_perm))
        self.num_groups   = int(max(1, num_groups))
        self.jitter       = float(jitter)

        self.alpha         = float(alpha)
        self.ema_decay     = float(ema_decay)
        self.regroup_every = int(max(1, regroup_every))
        self.beta0         = float(beta0)
        self.beta1         = float(beta1)
        self.temp0         = float(temp0)
        self.temp1         = float(temp1)
        self.gamma         = float(gamma)
        self.clip_min      = float(clip_min)
        self.lam           = float(lam)
        self.sim_whiten    = bool(sim_whiten)
        self.projection_power = float(projection_power)
        self.magnitude_power = float(magnitude_power)

        self.warmup_rounds   = int(max(0, warmup_rounds))
        self.min_stay_rounds = int(max(0, min_stay_rounds))
        self.regroup_freeze_after = int(max(0, regroup_freeze_after))
        self.lam_schedule    = str(lam_schedule).lower()
        self.gamma_schedule  = str(gamma_schedule).lower()

        self.neutral_value   = float(neutral_value)
        self.normalize_round = bool(normalize_round)
        self.idle_ema        = float(idle_ema)

        self._printed_hparams = False
        self._log_hparams     = bool(log_hparams)
        self.strict_equal_groups = bool(strict_equal_groups)
        self.map_best_to_deepest = bool(map_best_to_deepest)
        self.intra_mix_eps = float(intra_mix_eps)
        self.use_target_in_shapley = bool(use_target_in_shapley)
        self.additive_utility = bool(additive_utility)

    @staticmethod
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()

    @staticmethod
    def _euc(a: torch.Tensor, b: torch.Tensor) -> float:
        return -torch.norm(a.flatten() - b.flatten()).item()

    @staticmethod
    def _pear(a: torch.Tensor, b: torch.Tensor) -> float:
        a, b = a.flatten(), b.flatten()
        if a.std() == 0 or b.std() == 0:
            return 0.0
        return float(np.corrcoef(a.cpu().numpy(), b.cpu().numpy())[0, 1])

    _SIM_FN = {"cosine": _cos.__func__, "euclidean": _euc.__func__, "pearson": _pear.__func__}

    @staticmethod
    def _as_proxies(it: Iterable[Any]) -> List[Any]:
        it = list(it)
        return it if it and hasattr(it[0], "cid") else []

    def _ensure_memory_defaults(self):
        if not hasattr(self, "mem"):
            self.mem = {}
        for name, val in [
            ("stale_half_life", 20),
            ("mem_max_age",     100),
            ("neutral_value",   1.0),
            ("idle_ema",        0.10),
            ("normalize_round", True),
            ("warmup_rounds",   20),
            ("min_stay_rounds", 5),
        ]:
            if not hasattr(self, name):
                setattr(self, name, val)

    def _stale_w(self, age: int) -> float:
        if age < 0:
            return 0.0
        hl = max(1e-6, float(getattr(self, "stale_half_life", 20)))
        return float(2.0 ** (-(float(age) / hl)))

    def _update_memory(self, slice_proxies, flat_deltas_raw, client_samples, client_ids, rnd: int) -> None:
        self._ensure_memory_defaults()
        cur_sig = int(flat_deltas_raw[0].numel()) if flat_deltas_raw else 0
        cid2idx = {c: i for i, c in enumerate(client_ids)}
        for p in slice_proxies:
            i = cid2idx[p.cid]
            raw = self._nan_guard(flat_deltas_raw[i].detach().cpu(), tag=f"mem[{p.cid}]")
            n_i = int(max(1, client_samples[i]))
            vnorm = self._vec_norm(raw)
            if vnorm == 0.0:
                logger.info(f"[OwenMC] storing ZERO vec for cid={p.cid} (round={rnd}, n={n_i})")
            self.mem[p.cid] = {
                "flat": raw,
                "n": n_i,
                "lid": int(getattr(p, "lid", 0)),
                "r": int(rnd),
                "sig": cur_sig,
            }

    def _count_mem_cov_by_lid(self, proxies_all: List[Any]) -> Dict[int, int]:
        cov: Dict[int, int] = {}
        for p in proxies_all:
            lid = int(getattr(p, "lid", 0))
            if p.cid in self.mem:
                cov[lid] = cov.get(lid, 0) + 1
            else:
                cov.setdefault(lid, 0)
        return cov

    def _mem_stats_by_lid(self, proxies_all: List[Any], D: int) -> Dict[int, dict]:
        stats: Dict[int, dict] = {}
        for p in proxies_all:
            lid = int(getattr(p, "lid", 0))
            rec = self.mem.get(p.cid, None)
            if lid not in stats:
                stats[lid] = {"cnt":0, "zero":0, "naninf":0, "age_sum":0, "mass_abs":0.0, "mass_signed":0.0}
            if rec is None:
                continue
            v = rec.get("flat", None)
            if not isinstance(v, torch.Tensor):
                continue
            vec = v.float().view(-1)
            if vec.numel() != D and D > 0:
                pass
            nrm = float(vec.norm(p=2).item())
            naninf = int((torch.isnan(vec) | torch.isinf(vec)).any().item())
            zero = 1 if nrm == 0.0 else 0
            age = 0
            stats[lid]["cnt"] += 1
            stats[lid]["zero"] += zero
            stats[lid]["naninf"] += naninf
            stats[lid]["mass_abs"] += nrm
            stats[lid]["mass_signed"] += nrm
        return stats

    def _rep_audit(self, rnd: int, rep_by_lid: Dict[int, torch.Tensor], proxies_all: List[Any],
               D: int, stale_w_fn, mem: dict, lam_eff: float, stale_half_life: float) -> None:
        accum = {}
        for p in proxies_all:
            rec = mem.get(p.cid, None)
            if rec is None:
                continue
            age = int(rnd) - int(rec.get("r", rnd))
            w = stale_w_fn(age)
            n_i = float(max(1, int(rec.get("n", 1))))
            lid = int(getattr(p, "lid", rec.get("lid", 0)))
            v = rec.get("flat", None)
            if not isinstance(v, torch.Tensor):
                continue
            nrm = float(v.float().view(-1).norm().item())
            accum[lid] = accum.get(lid, 0.0) + (w * n_i * nrm)
        try:
            rep_norms = {lid: float(rep.norm().item()) for lid, rep in rep_by_lid.items()}
            logger.info(f"[OwenMC][rnd {rnd}] rep_audit mass_abs≈{accum} ; rep_norms={rep_norms} "
                        f"(lam_eff={lam_eff:.3f}, hl={stale_half_life})")
            for lid, mass in accum.items():
                if mass > 0 and rep_norms.get(lid, 0.0) == 0.0:
                    logger.warning(f"[OwenMC][rnd {rnd}] ALERT: lid={lid} has mem mass {mass:.1f} but rep norm=0")
        except Exception:
            pass

    def _inject_group_prior(
        self,
        group_rep: Dict[int, torch.Tensor],
        t_hat: Optional[torch.Tensor],
        proxies_all: List[Any],
        eps_scale: float = 1e-4,
    ) -> None:
        if t_hat is None:
            return
        if not group_rep:
            return

        members_by_lid: Dict[int, int] = {}
        for p in proxies_all:
            lid = int(getattr(p, "lid", 0))
            members_by_lid[lid] = members_by_lid.get(lid, 0) + 1

        nz_norms = [v.norm().item() for v in group_rep.values() if v.numel() > 0 and v.norm().item() > 0]
        base = float(np.median(nz_norms)) if nz_norms else 1.0
        eps = float(eps_scale) * base

        D = next(iter(group_rep.values())).numel()
        if t_hat.numel() != D:
            return

        for lid, rep in list(group_rep.items()):
            if members_by_lid.get(lid, 0) <= 0:
                continue
            if rep.numel() == 0 or rep.norm().item() == 0.0:
                group_rep[lid] = rep + eps * t_hat

    def old_fleet_group_reps_from_memory(
        self,
        server,
        flat_deltas_raw,
        client_samples,
        client_ids,
        results,
        rnd: int,
    ) -> Dict[int, torch.Tensor]:
        self._ensure_memory_defaults()
        device = flat_deltas_raw[0].device if flat_deltas_raw else torch.device("cpu")
        D = int(flat_deltas_raw[0].numel()) if flat_deltas_raw else 1
        zero = torch.zeros(D, dtype=torch.float32, device=device)

        def _fix_dim(v: torch.Tensor, D: int) -> torch.Tensor:
            v = v.float().view(-1)
            n = int(v.numel())
            if n == D:
                return v
            if n < D:
                return torch.nn.functional.pad(v, (0, D - n))
            return v[:D]

        cid2idx = {cid: i for i, cid in enumerate(client_ids)}
        slice_proxies = [p for p, _ in results]
        proxies_all = self._collect_all_proxies(server)

        rep_by_lid: Dict[int, torch.Tensor] = {}

        for p in proxies_all:
            cid = p.cid
            if cid in cid2idx:
                i = cid2idx[cid]
                v = _fix_dim(flat_deltas_raw[i].to(device), D)
                n_i = float(max(1, int(client_samples[i])))
                w_stale = 1.0
                lid = int(getattr(p, "lid", 0))
            else:
                rec = self.mem.get(cid, None)
                if rec is None:
                    continue
                age = int(rnd) - int(rec.get("r", rnd))
                if age > int(getattr(self, "mem_max_age", 100)):
                    continue
                v = _fix_dim(rec["flat"].to(device), D)
                n_i = float(max(1, int(rec.get("n", 1))))
                w_stale = self._stale_w(age)
                if w_stale <= 0.0:
                    continue
                lid = int(rec.get("lid", 0))

            rep_by_lid[lid] = rep_by_lid.get(lid, zero.clone()) + (w_stale * n_i) * v

        if not rep_by_lid:
            return {0: zero.clone()}
        return rep_by_lid

    def _whiten_flat(self, flat: torch.Tensor, ref_numels: List[int], scales: List[float]) -> torch.Tensor:
        flat = flat.view(-1).float()
        D = int(sum(int(m) for m in ref_numels))
        if flat.numel() != D or not scales or len(scales) != len(ref_numels):
            return flat
        out = []
        off = 0
        for m, s in zip(ref_numels, scales):
            m = int(m)
            seg = flat[off:off+m]
            seg = seg / float(s if s and s > 1e-12 else 1.0)
            out.append(seg)
            off += m
        return torch.cat(out, dim=0)

    def _fleet_group_reps_from_memory(
        self,
        server,
        flat_deltas_raw,
        client_samples,
        client_ids,
        results,
        rnd: int,
    ) -> Dict[int, torch.Tensor]:
        self._ensure_memory_defaults()
        device = flat_deltas_raw[0].device if flat_deltas_raw else torch.device("cpu")
        D = int(flat_deltas_raw[0].numel()) if flat_deltas_raw else 1
        zero = torch.zeros(D, dtype=torch.float32, device=device)

        def _fix_dim(v: torch.Tensor, D: int) -> torch.Tensor:
            v = v.float().view(-1)
            n = int(v.numel())
            if n == D:
                return v
            if n < D:
                return torch.nn.functional.pad(v, (0, D - n))
            return v[:D]

        cid2idx = {cid: i for i, cid in enumerate(client_ids)}
        proxies_all = self._collect_all_proxies(server)

        rep_by_lid: Dict[int, torch.Tensor] = {}
        self._rep_wsum_acc = {}

        for p in proxies_all:
            cid = p.cid
            lid_now = int(getattr(p, "lid", 0))

            if cid in cid2idx:
                i = cid2idx[cid]
                v = _fix_dim(flat_deltas_raw[i].to(device), D)
                n_i = float(max(1, int(client_samples[i])))
                w_stale = 1.0
            else:
                rec = self.mem.get(cid, None)
                if rec is None:
                    continue
                age = int(rnd) - int(rec.get("r", rnd))
                if age > int(getattr(self, "mem_max_age", 100)):
                    continue
                v = _fix_dim(rec["flat"].to(device), D)
                n_i = float(max(1, int(rec.get("n", 1))))
                w_stale = self._stale_w(age)
                if w_stale <= 0.0:
                    continue

            rep_by_lid[lid_now] = rep_by_lid.get(lid_now, zero.clone()) + (w_stale * n_i) * v
            if not hasattr(self, "_rep_wsum_acc"):
                self._rep_wsum_acc = {}
            self._rep_wsum_acc[lid_now] = self._rep_wsum_acc.get(lid_now, 0.0) + float(w_stale * n_i)

        lids_present = {int(getattr(p, "lid", 0)) for p in proxies_all}
        for lid in lids_present:
            if lid not in rep_by_lid:
                rep_by_lid[lid] = zero.clone()

        try:
            rep_norms = {lid: float(rep.norm(p=2).item()) for lid, rep in rep_by_lid.items()}
            logger.info(f"[OwenMC][rnd {rnd}] rep_stats_fix [‖rep‖]: {rep_norms}")
        except Exception:
            pass

        mu = 0.70
        _mu_env = __import__("os").environ.get("SNOWFL_TIER_REP_EMA", "").strip()
        if _mu_env:
            mu = float(_mu_env)
            if not getattr(self, "_tier_rep_ema_banner", False):
                self._tier_rep_ema_banner = True
                logger.info(f"[TIER-REP-EMA] tier-aggregate smoothing mu={mu:.2f} (env override)")
        prev = getattr(self, "_rep_ema", {})
        smoothed = {}
        for lid, v in rep_by_lid.items():
            v_prev = prev.get(lid, None)
            if isinstance(v_prev, torch.Tensor) and v_prev.numel() == v.numel():
                smoothed[lid] = mu * v_prev + (1.0 - mu) * v
            else:
                smoothed[lid] = v
        self._rep_ema = {lid: smoothed[lid].detach() for lid in smoothed}
        rep_by_lid = smoothed

        _wprev = getattr(self, "_rep_wsum_ema", {})
        _wsm = {}
        for lid in rep_by_lid:
            w_now = float(self._rep_wsum_acc.get(lid, 0.0))
            w_pv = _wprev.get(lid, None)
            _wsm[lid] = (mu * float(w_pv) + (1.0 - mu) * w_now) if w_pv is not None else w_now
        self._rep_wsum_ema = dict(_wsm)
        self._rep_wsum = dict(_wsm)

        return rep_by_lid

    def coalition_utility_grouprep(
        self,
        coal: List[int],
        group_rep: Dict[int, torch.Tensor],
        t_hat: Optional[torch.Tensor],
        lam: float,
    ) -> float:
        if not coal:
            return 0.0
        _pp = float(getattr(self, "projection_power", 0.5))
        _additive = bool(getattr(self, "additive_utility", False))

        if _additive:
            u = 0.0
            for g in coal:
                v = group_rep[g].view(-1).float()
                if t_hat is not None:
                    proj = float(torch.dot(v, t_hat).item())
                    if proj > 0.0:
                        u += proj ** _pp
                m = float(v.norm(p=2).item())
                if m > 0.0:
                    u += float(lam) * (m ** _pp)
            return u

        proj_sum = 0.0
        if t_hat is not None:
            for g in coal:
                v = group_rep[g].view(-1).float()
                proj = float(torch.dot(v, t_hat).item())
                if proj > 0.0:
                    proj_sum += proj
        proj_term = (proj_sum ** _pp) if proj_sum > 0.0 else 0.0
        mag_sum = 0.0
        for g in coal:
            mag_sum += float(group_rep[g].view(-1).float().norm(p=2).item())
        mag_term = (mag_sum ** _pp) if mag_sum > 0.0 else 0.0
        return proj_term + float(lam) * mag_term

    def _group_shapley_from_rep(
        self,
        group_rep: Dict[int, torch.Tensor],
        target_vec: Optional[torch.Tensor],
        lam: float = 0.0,
        seed: Optional[int] = None,
        coalition_utility_fn=None,
    ) -> Dict[int, float]:
        groups = list(group_rep.keys())
        if not groups:
            return {}

        t = None
        if isinstance(target_vec, torch.Tensor) and target_vec.numel() > 0:
            t = target_vec.view(-1).float()
            t = t / (t.norm(p=2) + 1e-12)

        if coalition_utility_fn is not None:
            _U_cache: Dict[tuple, float] = {}
            def U(coal: List[int]) -> float:
                key = tuple(sorted(int(c) for c in coal))
                if key in _U_cache:
                    return _U_cache[key]
                try:
                    val = float(coalition_utility_fn(list(key), group_rep))
                except Exception as _e:
                    logger.warning(f"[owen_val_util] coalition utility failed for {key}: {_e}; "
                                   f"falling back to geometry utility for this coalition")
                    val = self.coalition_utility_grouprep(list(key), group_rep, t, float(lam)) if key else 0.0
                _U_cache[key] = val
                return val
        else:
            def U(coal: List[int]) -> float:
                return self.coalition_utility_grouprep(coal, group_rep, t, float(lam))

        rng = np.random.default_rng(seed)
        n_perm = int(max(1, getattr(self, "n_perm", 20)))
        k = max(1, n_perm // 2)
        phi = {g: 0.0 for g in groups}

        _signed = coalition_utility_fn is not None
        _u0 = U([]) if _signed else 0.0

        for _ in range(k):
            order = rng.permutation(groups).tolist()
            for ord_ in (order, list(reversed(order))):
                prefix, u_prev = [], _u0
                for g in ord_:
                    u_next = U(prefix + [g])
                    delta = u_next - u_prev
                    if delta < 0.0 and not _signed:
                        delta = 0.0
                    phi[g] += delta
                    prefix.append(g)
                    u_prev = u_next

        used = 2 * k
        if used < n_perm:
            order = rng.permutation(groups).tolist()
            prefix, u_prev = [], _u0
            for g in order:
                u_next = U(prefix + [g])
                delta = u_next - u_prev
                if delta < 0.0 and not _signed:
                    delta = 0.0
                phi[g] += delta
                prefix.append(g)
                u_prev = u_next
            used += 1

        inv = 1.0 / float(used)
        _signed_phi = (coalition_utility_fn is not None
                       and __import__("os").environ.get("SNOWFL_OWEN_SIGNED_PHI", "0") == "1")
        for g in groups:
            phi[g] = (phi[g] * inv) if _signed_phi else max(0.0, phi[g] * inv)

        total_phi = sum(phi.values())
        total_u = U(groups)
        if total_phi > 0 and total_u > 0:
            scale = float(total_u / total_phi)
            for g in groups:
                phi[g] *= scale

        return phi

    def old_group_shapley_from_rep(
        self,
        group_rep: Dict[int, torch.Tensor],
        target_vec: Optional[torch.Tensor],
        lam: float = 0.0,
        seed: Optional[int] = None,
    ) -> Dict[int, float]:
        groups = list(group_rep.keys())
        if not groups:
            return {}
        phi = {g: 0.0 for g in groups}
        rng = np.random.default_rng(seed)
        lam_local = float(lam)

        def _coal_u(coal):
            if not coal:
                return 0.0
            S = torch.stack([group_rep[g] for g in coal], dim=0).sum(dim=0)

            if target_vec is not None and target_vec.numel() > 0:
                t = target_vec
                tnorm = t.norm(p=2)
                if tnorm.item() > 0:
                    t_hat = t / tnorm
                    if getattr(self, "aggressive_mode", False):
                        signed_proj = float(torch.dot(S, t_hat).item())
                        mag = float(S.norm(p=2).item())
                        return signed_proj + lam_local * mag
                    else:
                        proj_pos = 0.0
                        for g in coal:
                            v = group_rep[g]
                            if v.numel() == 0:
                                continue
                            proj = float(torch.dot(v, t_hat).item())
                            if proj > 0.0:
                                proj_pos += proj
                        mag = float(S.norm(p=2).item())
                        return proj_pos + lam_local * mag

            return float(S.norm(p=2).item())

        n_perm = int(max(1, getattr(self, "n_perm", 20)))
        for _ in range(n_perm):
            order = rng.permutation(groups).tolist()
            prefix, u_prev = [], 0.0
            for g in order:
                u_next = _coal_u(prefix + [g])
                phi[g] += (u_next - u_prev)
                prefix.append(g); u_prev = u_next

        scale = float(n_perm)
        for g in groups:
            phi[g] /= scale
        return phi

    def _spearman_rank_corr(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b) or len(a) == 0:
            return float('nan')
        x = np.asarray(a, dtype=float)
        y = np.asarray(b, dtype=float)
        rx = x.argsort().argsort().astype(float)
        ry = y.argsort().argsort().astype(float)
        for ranks, vals in ((rx, x), (ry, y)):
            _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
            avg = np.bincount(inv, ranks) / counts
            ranks[:] = avg[inv]
        sx = (rx - rx.mean()) / (rx.std() + 1e-12)
        sy = (ry - ry.mean()) / (ry.std() + 1e-12)
        return float(np.mean(sx * sy))

    def _flatten_pad(self, upd_list: List[torch.Tensor], ref_numels: List[int]) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        L = len(ref_numels)
        for i in range(L):
            m = int(ref_numels[i])
            if i >= len(upd_list) or upd_list[i] is None:
                chunks.append(torch.zeros(m, dtype=torch.float32))
                continue
            v = upd_list[i].flatten().float()
            n = int(v.numel())
            if n == m:
                chunks.append(v)
            elif n < m:
                pad = m - n
                chunks.append(torch.nn.functional.pad(v, (0, pad)))
            else:
                chunks.append(v[:m])
        return torch.cat(chunks, dim=0)

    def _collect_all_proxies(self, server) -> List[Any]:
        mgr = server.client_manager()
        proxies = self._as_proxies(mgr.all())
        if proxies:
            return proxies
        for attr in mgr.__dict__.values():
            if isinstance(attr, (list, dict)):
                vals = attr.values() if isinstance(attr, dict) else attr
                proxies = self._as_proxies(vals)
                if proxies:
                    return proxies
        return []

    def _dump(self, proxies: Sequence[Any], tag: str) -> None:
        grp: Dict[int, List[str]] = {}
        for p in proxies:
            grp.setdefault(getattr(p, "lid", -1), []).append(str(p.cid))
        logger.info(f"[OwenMC] FULL groups {tag}: {grp}")

    def _ensure_value_defaults(self, server) -> List[Any]:
        proxies = self._collect_all_proxies(server)
        for p in proxies:
            if not hasattr(p, "value"):
                p.value = float(self.neutral_value)
            if not hasattr(p, "value_ema"):
                p.value_ema = float(self.neutral_value)
        return proxies

    def _pairwise_sim(self, updates: List[List[torch.Tensor]]) -> torch.Tensor:
        fn = self._SIM_FN[self.similarity]
        n = len(updates)
        M = torch.zeros((n, n))
        for i in range(n):
            M[i, i] = 1.0
            for j in range(i + 1, n):
                shared = [fn(a, b) for a, b in zip(updates[i], updates[j]) if a is not None and b is not None]
                val = float(np.mean(shared)) if shared else 0.0
                M[i, j] = M[j, i] = val
        return M

    def _flatten(self, upd_list: List[torch.Tensor]) -> torch.Tensor:
        vecs = [t.flatten() for t in upd_list if t is not None]
        if not vecs:
            return torch.zeros(1)
        return torch.cat(vecs).float()

    def _build_group_reps(
        self,
        lid_to_idx: Dict[int, List[int]],
        flat_deltas: List[torch.Tensor],
        client_samples: List[int],
    ) -> Dict[int, torch.Tensor]:
        reps: Dict[int, torch.Tensor] = {}
        D = int(flat_deltas[0].numel()) if flat_deltas else 1
        zero = torch.zeros(D, dtype=torch.float32)
        for lid, idxs in lid_to_idx.items():
            if not idxs:
                reps[lid] = zero.clone()
                continue
            s = torch.tensor([max(1, int(client_samples[i])) for i in idxs], dtype=torch.float32)
            M = torch.stack([flat_deltas[i] for i in idxs], dim=0)
            g = (s[:, None] * M).sum(dim=0)
            reps[lid] = g
        return reps

    def _coalition_utility(
        self,
        coalition: List[int],
        group_rep: Dict[int, torch.Tensor],
        target: Optional[torch.Tensor],
    ) -> float:
        if not coalition:
            return 0.0

        if target is not None:
            tnorm = target.norm(p=2)
            if tnorm.item() > 0:
                t_hat = target / tnorm
                proj_pos = 0.0
                for g in coalition:
                    v = group_rep[g]
                    if v.numel() == 0:
                        continue
                    proj = float(torch.dot(v, t_hat).item())
                    if proj > 0.0:
                        proj_pos += proj
                S = torch.stack([group_rep[g] for g in coalition], dim=0).sum(dim=0)
                mag = float(S.norm(p=2).item())
                return proj_pos + self.lam * mag

        S = torch.stack([group_rep[g] for g in coalition], dim=0).sum(dim=0)
        return float(S.norm(p=2).item())

    def _group_shapley(
        self,
        lid_to_idx: Dict[int, List[int]],
        flat_deltas: List[torch.Tensor],
        client_samples: List[int],
        target_vec: Optional[torch.Tensor],
        seed: Optional[int] = None,
    ) -> Dict[int, float]:
        groups = list(lid_to_idx.keys())
        if not groups:
            return {}
        rep = self._build_group_reps(lid_to_idx, flat_deltas, client_samples)
        phi = {g: 0.0 for g in groups}
        rng = np.random.default_rng(seed)

        for _ in range(self.n_perm):
            order = rng.permutation(groups).tolist()
            prefix, u_prev = [], 0.0
            for g in order:
                u_next = self._coalition_utility(prefix + [g], rep, target_vec)
                phi[g] += (u_next - u_prev)
                prefix.append(g); u_prev = u_next

        scale = float(self.n_perm)
        for g in groups:
            phi[g] /= scale
        return phi

    def _layer_rms(self, updates: List[List[torch.Tensor]]) -> List[float]:
        L = len(updates[0]) if updates else 0
        scales: List[float] = []
        eps = 1e-8
        for i in range(L):
            vals = []
            for u in updates:
                t = u[i]
                if t is not None:
                    v = t.float().flatten()
                    if v.numel() > 0:
                        vals.append(v)
            if vals:
                cat = torch.cat(vals, dim=0)
                rms = torch.sqrt((cat * cat).mean()).item()
                scales.append(rms if rms > eps else 1.0)
            else:
                scales.append(1.0)
        return scales

    def _flatten_pad_scaled(
        self,
        upd_list: List[torch.Tensor],
        ref_numels: List[int],
        scales: List[float],
    ) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        L = len(ref_numels)
        for i in range(L):
            m = int(ref_numels[i])
            s = float(scales[i]) if i < len(scales) else 1.0
            if i >= len(upd_list) or upd_list[i] is None:
                chunks.append(torch.zeros(m, dtype=torch.float32))
                continue
            v = upd_list[i].float().flatten()
            if s != 1.0:
                v = v / s
            n = int(v.numel())
            if n == m:
                chunks.append(v)
            elif n < m:
                chunks.append(torch.nn.functional.pad(v, (0, m - n)))
            else:
                chunks.append(v[:m])
        return torch.cat(chunks, dim=0)

    def _regroup(self, server, default_val: float, cur_round: int = -1):
        proxies = self._collect_all_proxies(server)
        if not proxies:
            logger.info("[OwenMC] No proxies found to regroup - skipping.")
            return

        try:
            exits = int(getattr(server, "no_of_exits", self.num_groups))
        except Exception:
            exits = self.num_groups
        G_cfg = max(1, int(self.num_groups))
        G = max(1, min(G_cfg, exits, len(proxies)))
        if G != G_cfg:
            logger.info(f"[OwenMC] Adjusting num_groups from {G_cfg} to {G} "
                        f"(exits={exits}, clients={len(proxies)})")

        self._dump(proxies, "BEFORE")

        vals = np.array([
            float(getattr(p, "value", getattr(p, "value_ema", self.neutral_value)))
            for p in proxies
        ], dtype=float)

        _relmode = __import__("os").environ.get("SNOWFL_REGROUP_REL", "0")
        if int(cur_round) >= 0:
            neutral = float(self.neutral_value)
            _gm3 = None
            if _relmode == "3":
                _l3 = np.array([int(getattr(p, "lid", 0)) for p in proxies])
                _fn = getattr(self, "_fresh_n", None)
                if __import__("os").environ.get("SNOWFL_OWEN_FIX2_BC", "0") == "1" and isinstance(_fn, dict):
                    _sc3 = np.array([int(_fn.get(str(p.cid), 0)) > 0 for p in proxies])
                    _gm3 = {int(g): float(vals[(_l3 == g) & _sc3].mean()) if ((_l3 == g) & _sc3).any() else float(vals[_l3 == g].mean()) for g in np.unique(_l3)}
                    for i in range(len(proxies)):
                        if not _sc3[i]:
                            vals[i] = _gm3[int(_l3[i])]
                    logger.info(f"[OwenMC][REGROUP-BC] rnd={cur_round} unscored clients set to their tier mean: {int((~_sc3).sum())}")
                else:
                    _gm3 = {int(g): float(vals[_l3 == g].mean()) for g in np.unique(_l3)}
            for i, p in enumerate(proxies):
                rec = self.mem.get(p.cid, None)
                if rec is None or "r" not in rec:
                    continue
                age = int(cur_round) - int(rec["r"])
                if age <= 0:
                    continue
                w = self._stale_w(age)
                _c3 = _gm3[int(getattr(p, "lid", 0))] if _gm3 is not None else neutral
                vals[i] = _c3 + w * (vals[i] - _c3)

        if self.jitter and self.jitter > 0:
            vals = vals + np.random.uniform(-self.jitter, self.jitter, size=vals.shape)

        if _relmode in ("1", "2", "3"):
            _lids = np.array([int(getattr(p, "lid", 0)) for p in proxies])
            _rel = np.zeros_like(vals)
            _tb = np.random.default_rng(1000003 * (int(__import__("os").environ.get("SNOWFL_SEED", "0") or 0) + 1) + max(0, int(cur_round))).random(len(vals))
            for _g in np.unique(_lids):
                _m = _lids == _g
                if _relmode in ("2", "3"):
                    _r = np.argsort(np.lexsort((_tb[_m], vals[_m])), kind="stable")
                else:
                    _r = np.argsort(np.argsort(vals[_m], kind="stable"), kind="stable")
                _rel[_m] = (_r + 0.5) / float(_m.sum())
            logger.info(f"[OwenMC][REGROUP-REL] rnd={cur_round} ranking by within-group percentile over {len(np.unique(_lids))} groups")
            vals = _rel

        N = len(proxies)
        if N <= 1 or G == 1:
            for p in proxies:
                p.lid = 0
            self._dump(proxies, "AFTER")
            return

        _ucb = float(__import__("os").environ.get("SNOWFL_REGROUP_UCB", "0") or 0)
        if _ucb > 0 and _relmode in ("1", "2", "3") and bool(self.map_best_to_deepest):
            if not isinstance(getattr(self, "_deep_n", None), dict):
                self._deep_n = {}
            self._regroup_n = int(getattr(self, "_regroup_n", 0)) + 1
            _nd = np.array([float(self._deep_n.get(str(p.cid), 0)) for p in proxies])
            _bonus = _ucb * np.sqrt(np.log(1.0 + self._regroup_n) / (1.0 + _nd))
            vals = vals + _bonus
            logger.info(f"[OwenMC][REGROUP-UCB] rnd={cur_round} c={_ucb} regroups={self._regroup_n} bonus[min,max]=({float(_bonus.min()):.3f},{float(_bonus.max()):.3f}) clients never deep={int((_nd == 0).sum())}")

        order = np.argsort(-vals)
        labels = np.full(N, -1, dtype=int)
        base = N // G
        extra = N % G
        offset = 0
        for g in range(G):
            cnt = base + (1 if g < extra else 0)
            if cnt > 0:
                sl = order[offset:offset + cnt]
                labels[sl] = g
                offset += cnt
        labels[labels < 0] = G - 1

        means = {g: float(vals[labels == g].mean()) if np.any(labels == g) else -np.inf for g in range(G)}
        rename = {old: new for new, old in enumerate(sorted(means, key=means.get, reverse=True))}
        for i, p in enumerate(proxies):
            p.lid = int(rename[int(labels[i])])
        if _ucb > 0 and isinstance(getattr(self, "_deep_n", None), dict) and bool(self.map_best_to_deepest):
            for p in proxies:
                if int(p.lid) == 0:
                    self._deep_n[str(p.cid)] = int(self._deep_n.get(str(p.cid), 0)) + 1

        try:
            self._group_map = {p.cid: int(getattr(p, "lid", 0)) for p in proxies}
        except Exception:
            pass

        self._dump(proxies, "AFTER")
        try:
            for p in self._collect_all_proxies(server):
                rec = self.mem.get(p.cid, None)
                if rec is not None:
                    rec["lid"] = int(getattr(p, "lid", rec.get("lid", 0)))
        except Exception:
            pass

    def _nan_guard(self, t: torch.Tensor, tag: str) -> torch.Tensor:
        if t is None:
            return t
        bad = torch.isnan(t) | torch.isinf(t)
        if bad.any():
            cnt = int(bad.sum().item())
            logger.warning(f"[OwenMC] {tag}: found {cnt} NaN/Inf entries; zeroing them")
            t = t.clone()
            t[bad] = 0.0
        return t

    def _vec_norm(self, v: Optional[torch.Tensor]) -> float:
        try:
            return float(v.float().view(-1).norm(p=2).item()) if v is not None else 0.0
        except Exception:
            return 0.0

    def _estimate_target(
        self,
        flat_deltas: List[torch.Tensor],
        client_samples: List[int],
        ema_decay: float = 0.9,
    ) -> Optional[torch.Tensor]:
        if not flat_deltas:
            return None
        s = torch.tensor([max(1, int(x)) for x in client_samples], dtype=torch.float32)
        s = s / s.sum()
        T = torch.stack(flat_deltas, dim=0)
        t = (s[:, None] * T).sum(dim=0)
        n = t.norm(p=2)
        if n.item() == 0.0:
            return None
        t = t / n

        prev = getattr(self, "_tgt_ema", None)
        if isinstance(prev, torch.Tensor) and prev.numel() == t.numel():
            if float(torch.dot(prev, t).item()) < 0.0:
                t = -t

        if isinstance(prev, torch.Tensor) and prev.numel() == t.numel():
            t = ema_decay * prev + (1.0 - ema_decay) * t
            n = t.norm(p=2)
            if n.item() > 0:
                t = t / n
        self._tgt_ema = t
        return t

    def old_estimate_target(
        self,
        flat_deltas: List[torch.Tensor],
        client_samples: List[int],
        ema_decay: float = 0.9,
    ) -> Optional[torch.Tensor]:
        if not flat_deltas:
            return None
        s = torch.tensor([max(1, int(x)) for x in client_samples], dtype=torch.float32)
        s = s / s.sum()
        T = torch.stack(flat_deltas, dim=0)
        t = (s[:, None] * T).sum(dim=0)
        n = t.norm(p=2)
        if n.item() == 0.0:
            return None
        t = t / n

        prev = getattr(self, "_tgt_ema", None)
        if isinstance(prev, torch.Tensor) and prev.numel() == t.numel():
            t = (ema_decay * prev + (1.0 - ema_decay) * t)
            n = t.norm(p=2)
            if n.item() > 0:
                t = t / n
        self._tgt_ema = t
        return t

    def _desired_exit_proportions(self, strategy, no_of_exits: int) -> List[float]:
        import os
        try:
            widths = list(getattr(strategy, "width_scaling", []))
        except Exception:
            widths = []

        _tp_env = str(os.environ.get("SNOWFL_TIER_PROPS", "")).strip()
        if _tp_env:
            _tp = [float(x) for x in _tp_env.split(",")]
            if len(_tp) == int(no_of_exits) and sum(_tp) > 0:
                _tp = [p / sum(_tp) for p in _tp]
                print(f"[OWEN-ROUTING-QUOTA] mode=tier_props props={[round(p,3) for p in _tp]} "
                      f"(fleet quotas at N=100 ~= {[round(p*100) for p in _tp]})")
                return _tp
        _routing = str(os.environ.get("SNOWFL_OWEN_ROUTING_PROP", "")).strip().lower()
        _ne = max(1, int(no_of_exits))
        if not _routing:
            _routing = "uniform"

        _props = None
        if _routing == "floor":
            _f = float(os.environ.get("SNOWFL_OWEN_SHALLOW_FLOOR", "0.20"))
            _f = min(max(_f, 0.0), 1.0 / _ne)
            _deep = max(_f, 1.0 - _f * (_ne - 1))
            _props = [_f] * (_ne - 1) + [_deep]
            _s = sum(_props) or 1.0
            _props = [p / _s for p in _props]
        elif _routing == "uniform":
            _props = [1.0 / float(_ne)] * _ne

        if _props is not None:
            try:
                print(f"[OWEN-ROUTING-QUOTA] mode={_routing} props={[round(p,3) for p in _props]} "
                      f"(shallow_floor={os.environ.get('SNOWFL_OWEN_SHALLOW_FLOOR','0.20')}; "
                      f"per-exit clients/round at N=10 ~= {[round(p*10,1) for p in _props]})")
            except Exception:
                pass
            return _props

        if _routing in ("width1", "width") and widths and len(widths) == no_of_exits:
            w = np.array([max(1e-3, float(x)) for x in widths], dtype=float)
            return (w / w.sum()).tolist()

        if _routing == "sqrt" and widths and len(widths) == no_of_exits:
            w = np.array([max(1e-3, float(x)) for x in widths], dtype=float)
            v = np.sqrt(w)
            return (v / v.sum()).tolist()

        try:
            counts = getattr(strategy, "_trainables_per_exit", None)
            if counts and len(counts) == no_of_exits:
                v = np.array([max(1.0, float(x)) for x in counts], dtype=float)
                return (v / v.sum()).tolist()
        except Exception:
            pass

        try:
            if widths and len(widths) == no_of_exits:
                w = np.array([max(1e-3, float(x)) for x in widths], dtype=float)
                v = (w * w)
                return (v / v.sum()).tolist()
        except Exception:
            pass

        return [1.0 / float(no_of_exits)] * max(1, int(no_of_exits))

    def _get_client_selector(self, strategy, cid: str, L_full: int):
        try:
            if hasattr(strategy, "get_trainable_indices_for_client"):
                idxs = strategy.get_trainable_indices_for_client(cid)
                if idxs is None:
                    return None
                idxs = [int(i) for i in idxs if 0 <= int(i) < L_full]
                return idxs if idxs else None

            exit_map = getattr(strategy, "clients_exit", None)
            if isinstance(exit_map, dict) and cid in exit_map:
                exit_id = int(exit_map[cid])
                for name in ("_indices_per_exit", "indices_per_exit", "_exit_to_indices"):
                    per_exit = getattr(strategy, name, None)
                    if isinstance(per_exit, dict) and exit_id in per_exit:
                        idxs = [int(i) for i in per_exit[exit_id] if 0 <= int(i) < L_full]
                        return idxs if idxs else None
        except Exception:
            pass
        return None

    def _scale_only_full_width_tier(self, strategy) -> bool:
        try:
            pm = list(getattr(strategy, "pruning_mode", []) or [])
            if not pm or not all(str(p).lower() == "none" for p in pm):
                return False
            ws = [float(w) for w in (getattr(strategy, "width_scaling", []) or [])]
            if len(ws) < 2:
                return False
            deepest_full = ws[-1] >= 0.999
            any_narrower = any(w < 0.999 for w in ws[:-1])
            return bool(deepest_full and any_narrower)
        except Exception:
            return False

    def _min_fit_clients(self, strategy) -> int:
        for getter in (
            lambda: int(getattr(strategy, "min_fit_clients")),
            lambda: int(strategy.ckp.config.server.strategy.args.min_fit_clients),
        ):
            try:
                v = getter()
                if v > 0:
                    return v
            except Exception:
                pass
        return 0

    def _apply_regroup_strict_stable_deepest(
        self, strategy, proxies, round_idx: int, no_of_exits: int, rank_to_exit: dict
    ) -> None:
        import math
        from collections import Counter

        deepest = no_of_exits - 1
        base_map = {p.cid: int(rank_to_exit.get(int(getattr(p, "lid", 0)), 0)) for p in proxies}

        def _val(p):
            return float(getattr(p, "value", getattr(p, "value_ema", self.neutral_value)))

        vals = np.array([_val(p) for p in proxies], dtype=float)
        try:
            q75 = float(np.quantile(vals, 0.75)) if vals.size else self.neutral_value
        except Exception:
            q75 = self.neutral_value

        prev_map = getattr(strategy, "clients_exit", {}) or {}
        new_map = dict(base_map)

        for p in proxies:
            if int(prev_map.get(p.cid, -1)) == deepest and _val(p) >= q75:
                new_map[p.cid] = deepest

        n_total = len(proxies)
        mfc = self._min_fit_clients(strategy)
        floor = max(1, math.ceil(mfc / max(1, no_of_exits))) if mfc > 0 else 1
        floor = min(floor, n_total)

        deepest_members = [p.cid for p in proxies if new_map.get(p.cid) == deepest]
        if len(deepest_members) < floor:
            need = floor - len(deepest_members)
            candidates = sorted(
                (p for p in proxies if new_map.get(p.cid) != deepest),
                key=_val, reverse=True,
            )
            for p in candidates[:need]:
                new_map[p.cid] = deepest

        strategy.clients_exit = new_map
        strategy._clients_exit_last_change = {p.cid: int(round_idx) for p in proxies}
        try:
            cnts = Counter(new_map.values())
            logger.info(
                f"[OwenMC] exit assignment (strict/vit-stable-deepest, "
                f"floor={floor}) (exit:count) = {sorted(cnts.items())}"
            )
        except Exception:
            pass

    def _apply_regroup_to_strategy(self, strategy, proxies, round_idx: int):
        if not proxies or strategy is None:
            return

        try:
            no_of_exits = int(getattr(strategy, "no_of_exits", 0))
            if no_of_exits <= 0:
                no_of_exits = int(len(getattr(strategy, "blks_to_exit", []))) or 1
        except Exception:
            no_of_exits = 1

        ranks_present = sorted({int(getattr(p, "lid", 0)) for p in proxies})
        if self.map_best_to_deepest:
            rank_to_exit = {r: (no_of_exits - 1 - (r % no_of_exits)) for r in ranks_present}
        else:
            rank_to_exit = {r: (r % no_of_exits) for r in ranks_present}

        if bool(getattr(self, "strict_equal_groups", True)):
            if no_of_exits >= 2 and self._scale_only_full_width_tier(strategy):
                self._apply_regroup_strict_stable_deepest(
                    strategy, proxies, round_idx, no_of_exits, rank_to_exit
                )
                return
            _prev_exit_map = dict(getattr(strategy, "clients_exit", {}) or {})
            new_map = {}
            for p in proxies:
                lid = int(getattr(p, "lid", 0))
                new_map[p.cid] = int(rank_to_exit.get(lid, 0))

            strategy.clients_exit = new_map

            try:
                from collections import Counter as _Counter
                _n_moved = _n_up = _n_down = 0
                for _p in proxies:
                    _new_e = int(new_map.get(_p.cid, 0))
                    _old_e = int(_prev_exit_map.get(_p.cid, _new_e))
                    if _new_e != _old_e:
                        _n_moved += 1
                        if _new_e > _old_e:
                            _n_up += 1
                        else:
                            _n_down += 1
                _new_cnts = sorted(_Counter(new_map.values()).items())

                def _pval(_p):
                    return float(getattr(_p, "value", getattr(_p, "value_ema", self.neutral_value)))
                _by_val = sorted(proxies, key=_pval, reverse=True)
                _top5 = [(_p.cid, round(_pval(_p), 4), int(new_map.get(_p.cid, 0))) for _p in _by_val[:5]]
                _bot5 = [(_p.cid, round(_pval(_p), 4), int(new_map.get(_p.cid, 0))) for _p in _by_val[-5:]]
                logger.info(
                    f"[OWEN-REGROUP][rnd {round_idx}] n_moved={_n_moved} n_up={_n_up} n_down={_n_down} "
                    f"new_tier_counts(exit:count)={_new_cnts} "
                    f"top5(cid,val->exit)={_top5} bot5(cid,val->exit)={_bot5}"
                )
            except Exception:
                pass
            strategy._clients_exit_last_change = {p.cid: int(round_idx) for p in proxies}

            try:
                from collections import Counter
                cnts = Counter(new_map.values())
                logger.info(f"[OwenMC] exit assignment (strict) (exit:count) = {sorted(cnts.items())}")
            except Exception:
                pass
            return

        props = self._desired_exit_proportions(strategy, no_of_exits)[:no_of_exits]
        props = np.array(props, dtype=float)
        props = props / props.sum()
        N = len(proxies)
        quotas = np.floor(props * N).astype(int)
        remainder = N - int(quotas.sum())
        if remainder > 0:
            frac = (props * N) - np.floor(props * N)
            order_frac = np.argsort(-frac)
            for i in order_frac[:remainder]:
                quotas[i] += 1

        order = sorted(
            proxies,
            key=lambda p: float(getattr(p, "value", getattr(p, "value_ema", self.neutral_value))),
            reverse=True,
        )

        desired = {p.cid: int(rank_to_exit.get(int(getattr(p, "lid", 0)), 0)) for p in proxies}

        cur_map = getattr(strategy, "clients_exit", {}) or {}
        last_change = getattr(strategy, "_clients_exit_last_change", {}) or {}
        new_map = dict(cur_map)

        import os as _os_el
        _elig_on = _os_el.environ.get("SNOWFL_TIER_ELIG", "0") == "1"
        _tp_env_el = _os_el.environ.get("SNOWFL_TIER_PROPS", "").strip()
        def _initial_tier(cid: str) -> int:
            if _tp_env_el:
                _tp = [float(x) for x in _tp_env_el.split(",")]; _tp = [p / sum(_tp) for p in _tp]
                _n = int(getattr(strategy, "no_of_clients", len(proxies)))
                _cnt = [int(np.floor(p * _n)) for p in _tp]
                _frac = sorted(range(len(_tp)), key=lambda e: -((_tp[e] * _n) - np.floor(_tp[e] * _n)))
                for e in _frac[: _n - sum(_cnt)]:
                    _cnt[e] += 1
                _acc = 0
                for e, c in enumerate(_cnt):
                    _acc += c
                    if int(cid) < _acc:
                        return int(e)
                return int(no_of_exits - 1)
            return int(cid) % max(1, no_of_exits)
        if _elig_on and _os_el.environ.get("SNOWFL_DEVICE_CLASSES", "").strip():
            self._assign_with_device_classes(strategy, proxies, round_idx, no_of_exits, desired, quotas)
            return
        _cap = (lambda cid: _initial_tier(str(cid))) if _elig_on else (lambda cid: no_of_exits - 1)
        _blocked_up = 0

        buckets = {e: [] for e in range(no_of_exits)}
        for p in order:
            cid = p.cid
            tgt = desired[cid]
            if _elig_on and tgt > _cap(cid):
                _blocked_up += 1
                tgt = _cap(cid)
            prev = int(cur_map.get(cid, tgt))
            if prev != tgt:
                last_sw = int(last_change.get(cid, -10**9))
                if (round_idx - last_sw) < int(getattr(self, "min_stay_rounds", 5)):
                    tgt = prev
                else:
                    last_change[cid] = int(round_idx)
            new_map[cid] = tgt
            buckets[tgt].append(cid)

        for exit_i in range(no_of_exits):
            while len(buckets[exit_i]) > int(quotas[exit_i]):
                cid = buckets[exit_i].pop()
                moved = False
                for e2 in range(no_of_exits):
                    if len(buckets[e2]) < int(quotas[e2]) and (not _elig_on or e2 <= _cap(cid)):
                        buckets[e2].append(cid)
                        new_map[cid] = e2
                        moved = True
                        break
                if not moved:
                    buckets[exit_i].append(cid)
                    break

        strategy.clients_exit = new_map
        strategy._clients_exit_last_change = last_change
        if _elig_on or _tp_env_el or _os_el.environ.get("SNOWFL_REGROUP_LOG", "0") == "1":
            try:
                _up = sum(1 for c, e in new_map.items() if int(e) > int(cur_map.get(c, e)))
                _down = sum(1 for c, e in new_map.items() if int(e) < int(cur_map.get(c, e)))
                _occ = [sum(1 for e in new_map.values() if int(e) == k) for k in range(no_of_exits)]
                _capd = [sum(1 for c in new_map if _cap(c) == k) for k in range(no_of_exits)] if _elig_on else None
                logger.info(f"[REGROUP-MOVES] rnd={int(round_idx)} moved_up={_up} moved_down={_down} "
                            f"blocked_by_eligibility={_blocked_up} occupancy(shallow->deep)={_occ} "
                            f"device_classes={_capd} eligibility={'on' if _elig_on else 'off'}")
            except Exception as _e_rl:
                logger.info(f"[REGROUP-MOVES] rnd={int(round_idx)} log failed: {_e_rl}")

        try:
            from collections import Counter
            cnts = Counter(new_map.values())
            logger.info(f"[OwenMC] exit assignment (balanced) (exit:count) = {sorted(cnts.items())}")
        except Exception:
            pass

    def _assign_with_device_classes(self, strategy, proxies, round_idx, no_of_exits, desired, quotas):
        from src.server.strategies.utils_snow import device_class_of
        cur_map = dict(getattr(strategy, "clients_exit", {}) or {})
        last_change = dict(getattr(strategy, "_clients_exit_last_change", {}) or {})
        min_stay = int(getattr(self, "min_stay_rounds", 5))
        cap = {p.cid: int(device_class_of(p.cid, no_of_exits)) for p in proxies}
        val = {p.cid: float(getattr(p, "value", getattr(p, "value_ema", self.neutral_value))) for p in proxies}
        room = [int(q) for q in quotas]
        new_map = {}
        free = []
        for p in proxies:
            cid = p.cid
            prev = cur_map.get(cid, None)
            held = prev is not None and (int(round_idx) - int(last_change.get(cid, -10**9))) < min_stay
            if held and int(prev) <= cap[cid]:
                new_map[cid] = int(prev)
                room[int(prev)] -= 1
            else:
                free.append(cid)
        low_first = not bool(self.map_best_to_deepest)
        for e in range(no_of_exits - 1, 0, -1):
            cand = [c for c in free if cap[c] >= e]
            cand.sort(key=lambda c: (-int(desired.get(c, 0)), val[c] if low_first else -val[c], int(c)))
            take = cand[:max(0, room[e])]
            for c in take:
                new_map[c] = int(e)
            room[e] -= len(take)
            taken = set(take)
            free = [c for c in free if c not in taken]
        for c in free:
            new_map[c] = 0
        for cid, e in new_map.items():
            if int(cur_map.get(cid, e)) != int(e):
                last_change[cid] = int(round_idx)
        strategy.clients_exit = new_map
        strategy._clients_exit_last_change = last_change
        try:
            _up = sum(1 for c, e in new_map.items() if int(e) > int(cur_map.get(c, e)))
            _down = sum(1 for c, e in new_map.items() if int(e) < int(cur_map.get(c, e)))
            _blocked = sum(1 for c in new_map if int(desired.get(c, 0)) > cap[c])
            _occ = [sum(1 for e in new_map.values() if int(e) == k) for k in range(no_of_exits)]
            _capd = [sum(1 for c in new_map if cap[c] == k) for k in range(no_of_exits)]
            _viol = sum(1 for c, e in new_map.items() if int(e) > cap[c])
            logger.info(f"[REGROUP-MOVES] rnd={int(round_idx)} moved_up={_up} moved_down={_down} "
                        f"blocked_by_eligibility={_blocked} occupancy(shallow->deep)={_occ} "
                        f"device_classes={_capd} above_class={_viol} eligibility=on")
            logger.info(f"[OwenMC] exit assignment (balanced) (exit:count) = {list(enumerate(_occ))}")
        except Exception as _e_rl:
            logger.info(f"[REGROUP-MOVES] rnd={int(round_idx)} log failed: {_e_rl}")

    def _embed_update(self, strategy, exit_i, key, d, gshape):
        gshape = tuple(int(x) for x in gshape)
        if tuple(d.shape) == gshape:
            return d.float(), torch.ones(gshape, dtype=torch.bool)
        full = torch.zeros(gshape, dtype=torch.float32)
        cov = torch.zeros(gshape, dtype=torch.bool)
        spec = None
        try:
            pm = list(getattr(strategy, "pruning_mode", []) or [])
            ws = list(getattr(strategy, "width_scaling", []) or [])
            is_snip = (bool(getattr(strategy, "_snip_any", False)) and exit_i < len(pm)
                       and str(pm[exit_i]).lower() == "snip"
                       and exit_i in (getattr(strategy, "_exit_index_map", {}) or {})
                       and float(ws[exit_i] if exit_i < len(ws) else 1.0) < 0.999)
            if is_snip:
                spec = strategy._exit_index_map.get(exit_i, {}).get(key)
        except Exception:
            spec = None
        if len(gshape) != d.dim():
            return None
        if spec is not None and d.dim() in (2, 4):
            oi = torch.as_tensor(spec.get("out_idx") or list(range(gshape[0])), dtype=torch.long)
            ii = torch.as_tensor(spec.get("in_idx") or list(range(gshape[1])), dtype=torch.long)
            if int(oi.numel()) != int(d.shape[0]) or int(ii.numel()) != int(d.shape[1]):
                return None
            full[oi[:, None], ii[None, :]] = d.float()
            cov[oi[:, None], ii[None, :]] = True
            return full, cov
        if spec is not None and d.dim() == 1 and spec.get("out_idx") is not None:
            oi = torch.as_tensor(spec.get("out_idx"), dtype=torch.long)
            if int(oi.numel()) != int(d.shape[0]):
                return None
            full[oi] = d.float()
            cov[oi] = True
            return full, cov
        if any(int(a) > int(b) for a, b in zip(d.shape, gshape)):
            return None
        region = tuple(slice(0, int(m)) for m in d.shape)
        full[region] = d.float()
        cov[region] = True
        return full, cov

    def _shapley_diag(self, strategy, rnd, client_ids, client_samples, updates, flats, current_weights,
                      ref_numels, scales, t_hat_raw, t_hat_white, lam, new_values, client_exit_fn,
                      target_raw=None):
        import os, json, time
        t0 = time.time()
        K = len(client_ids)
        if K < 2 or K > 12 or self.valloader is None:
            return
        keys = list(getattr(strategy, "global_sd_keys", []) or [])
        if len(keys) != len(current_weights):
            logger.warning(f"[SHAP-DIAG][rnd {rnd}] key count {len(keys)} != weights {len(current_weights)}")
            return
        dev = self.device
        if getattr(self, "_sd_xy", None) is None:
            n_s = int(os.environ.get("SNOWFL_SHAP_DIAG_SAMPLES", "1000") or 1000)
            xs, ys, got = [], [], 0
            for vx, vy in self.valloader:
                xs.append(vx)
                ys.append(vy)
                got += int(vx.shape[0])
                if got >= n_s:
                    break
            self._sd_xy = (torch.cat(xs, 0)[:n_s].to(dev), torch.cat(ys, 0)[:n_s].to(dev))
            self.model.to(dev)
            _msd = set(self.model.state_dict().keys())
            logger.info(f"[SHAP-DIAG] validation subset n={int(self._sd_xy[0].shape[0])} "
                        f"keys_in_model={sum(1 for k in keys if k in _msd)}/{len(keys)}")
        self.model.to(dev)
        X, Y = self._sd_xy[0].to(dev), self._sd_xy[1].to(dev)
        self._sd_xy = (X, Y)
        gshapes = [tuple(np.asarray(w).shape) for w in current_weights]
        base = torch.cat([torch.from_numpy(np.asarray(w, dtype=np.float32)).reshape(-1) for w in current_weights]).to(dev)
        exits = [int(client_exit_fn(c)) for c in client_ids]
        E_rows, C_rows, n_fail, n_emb = [], [], 0, 0
        for k in range(K):
            segs, covs = [], []
            for gidx, (gs, m) in enumerate(zip(gshapes, ref_numels)):
                d = updates[k][gidx] if gidx < len(updates[k]) else None
                if d is None:
                    segs.append(torch.zeros(int(m), dtype=torch.float32))
                    covs.append(torch.zeros(int(m), dtype=torch.bool))
                    continue
                res = self._embed_update(strategy, exits[k], keys[gidx], d, gs)
                if res is None:
                    n_fail += 1
                    segs.append(torch.zeros(int(m), dtype=torch.float32))
                    covs.append(torch.zeros(int(m), dtype=torch.bool))
                    continue
                if tuple(d.shape) != tuple(gs):
                    n_emb += 1
                segs.append(res[0].reshape(-1))
                covs.append(res[1].reshape(-1))
            E_rows.append(torch.cat(segs, 0))
            C_rows.append(torch.cat(covs, 0))
        Fm = torch.stack(E_rows, 0).to(dev)
        Cm = torch.stack(C_rows, 0).float().to(dev)
        nvec = torch.tensor([max(1, int(x)) for x in client_samples], dtype=torch.float32, device=dev)
        agg_cos = float("nan")
        agg_rel = float("nan")
        try:
            if isinstance(target_raw, torch.Tensor) and int(target_raw.numel()) == int(Fm.shape[1]):
                _num = (nvec[:, None] * Fm).sum(0)
                _den = (nvec[:, None] * Cm).sum(0)
                _all = torch.where(_den > 0, _num / _den.clamp(min=1e-12), torch.zeros_like(_num))
                _tg = target_raw.view(-1).float().to(dev)
                agg_cos = float(torch.dot(_all, _tg).item() / (float(_all.norm().item()) * float(_tg.norm().item()) + 1e-12))
                agg_rel = float((_all - _tg).norm().item() / (float(_tg.norm().item()) + 1e-12))
        except Exception:
            pass
        model = self.model
        was_training = bool(model.training)
        model.train()
        prev_active = getattr(model, "active_exit", None)
        try:
            model.active_exit = None
        except Exception:
            pass

        def _util(code):
            sel = torch.tensor([float((code >> i) & 1) for i in range(K)], dtype=torch.float32, device=dev) * nvec
            num = (sel[:, None] * Fm).sum(0)
            den = (sel[:, None] * Cm).sum(0)
            delta = torch.where(den > 0, num / den.clamp(min=1e-12), torch.zeros_like(num))
            w = base + delta
            sd, off = {}, 0
            for kname, shp, m in zip(keys, gshapes, ref_numels):
                sd[kname] = w[off:off + int(m)].view(shp)
                off += int(m)
            model.load_state_dict(sd, strict=False)
            ls_tot, ac_tot = None, None
            with torch.no_grad():
                for b0 in range(0, int(X.shape[0]), 500):
                    xb, yb = X[b0:b0 + 500], Y[b0:b0 + 500]
                    outs = model(xb)
                    if not isinstance(outs, (list, tuple)):
                        outs = [outs]
                    ls = torch.stack([torch.nn.functional.cross_entropy(o, yb, reduction="sum") for o in outs])
                    ac = torch.stack([(o.argmax(1) == yb).float().sum() for o in outs])
                    ls_tot = ls if ls_tot is None else ls_tot + ls
                    ac_tot = ac if ac_tot is None else ac_tot + ac
            nn_ = float(X.shape[0])
            return float(ls_tot.mean().item() / nn_), float(ac_tot.mean().item() / nn_), int(ls_tot.numel())

        n_coal = 1 << K
        u_loss = [0.0] * n_coal
        u_acc = [0.0] * n_coal
        n_exits_seen = 0
        light = os.environ.get("SNOWFL_SHAP_DIAG_LIGHT", "0") == "1"
        for code in ([0, n_coal - 1] if light else range(n_coal)):
            l_, a_, n_exits_seen = _util(code)
            u_loss[code] = l_
            u_acc[code] = a_
        try:
            model.active_exit = prev_active
        except Exception:
            pass
        if not was_training:
            model.eval()

        pp = float(getattr(self, "projection_power", 0.5))
        rows = []
        for k, cid in enumerate(client_ids):
            fr = flats[k].view(-1).float()
            nr = float(fr.norm(p=2).item())
            al = 0.0
            if t_hat_white is not None and nr > 1e-10:
                vw = self._whiten_flat(fr, ref_numels, scales) if getattr(self, "sim_whiten", True) else fr
                vw = vw / (vw.norm(p=2) + 1e-12)
                al = max(0.0, float(torch.dot(vw, t_hat_white.view(-1)).item()))
            pj = float(torch.dot(fr, t_hat_raw.view(-1)).item()) if t_hat_raw is not None else 0.0
            rows.append({
                "cid": str(cid), "exit": int(exits[k]), "n": int(client_samples[k]),
                "score": float(new_values.get(cid, float("nan"))),
                "norm": nr, "align": al,
                "additive": (max(0.0, pj) ** pp) + float(lam) * (nr ** pp),
                "true_norm": float(Fm[k].norm(p=2).item()),
            })
        out = {"round": int(rnd), "K": int(K), "n_val": int(X.shape[0]), "n_exits": int(n_exits_seen), "light": bool(light),
               "embedded_tensors": int(n_emb), "embed_failures": int(n_fail),
               "agg_cos": agg_cos, "agg_rel_err": agg_rel,
               "clients": rows, "u_loss": u_loss, "u_acc": u_acc,
               "seconds": round(time.time() - t0, 1)}
        rd = os.environ.get("SNOWFL_RUN_DIR", ".")
        with open(os.path.join(rd, "shapley_diag.jsonl"), "a") as fh:
            fh.write(json.dumps(out) + "\n")
        logger.info(f"[SHAP-DIAG][rnd {rnd}] K={K} coalitions={n_coal} exits={n_exits_seen} "
                    f"embedded={n_emb} failed={n_fail} agg_cos={agg_cos:.4f} agg_rel_err={agg_rel:.4f} base_loss={u_loss[0]:.4f} all_loss={u_loss[n_coal - 1]:.4f} "
                    f"base_acc={u_acc[0]:.4f} all_acc={u_acc[n_coal - 1]:.4f} t={time.time() - t0:.1f}s")

    def _pairwise_sim_flat(self, flats: List[torch.Tensor]) -> torch.Tensor:
        if not flats:
            return torch.zeros(0, 0)
        X = torch.stack([f / (f.norm() + 1e-12) for f in flats], dim=0)
        return (X @ X.T).clamp(min=-1.0, max=1.0)

    def _get_trainable_selector(self, strategy, L: int):
        sel = None
        try:
            if hasattr(strategy, "_trainable_idx") and strategy._trainable_idx:
                sel = list(map(int, strategy._trainable_idx))
            elif hasattr(strategy, "trainable_idx") and strategy.trainable_idx:
                sel = list(map(int, strategy.trainable_idx))
            elif hasattr(strategy, "_trainable_mask") and strategy._trainable_mask is not None:
                m = np.asarray(strategy._trainable_mask).astype(bool)
                if m.size == L:
                    sel = m
            elif hasattr(strategy, "trainable_mask") and strategy.trainable_mask is not None:
                m = np.asarray(strategy.trainable_mask).astype(bool)
                if m.size == L:
                    sel = m
        except Exception:
            sel = None
        if isinstance(sel, (list, tuple)):
            sel = [i for i in sel if 0 <= int(i) < L]
            if not sel:
                sel = None
        elif isinstance(sel, np.ndarray):
            if sel.dtype != bool or sel.size != L:
                sel = None
        return sel

    def _slice_by_selector(self, weights_list: List[np.ndarray], sel, expect_len: Optional[int] = None) -> List[np.ndarray]:
        if sel is None:
            return weights_list
        if isinstance(sel, (list, tuple)):
            out = [weights_list[i] for i in sel]
        else:
            out = [w for w, keep in zip(weights_list, sel) if bool(keep)]
        if expect_len is not None and len(out) != expect_len:
            logger.warning(f"[OwenMC] selector produced {len(out)} layers, expected {expect_len}")
        return out

    def _safe_flatten_pad_list(self, base_list: List[np.ndarray], other_list: List[np.ndarray]) -> List[torch.Tensor]:
        diffs: List[torch.Tensor] = []
        L = len(base_list)
        for i in range(L):
            b = base_list[i]
            n = other_list[i] if i < len(other_list) else None
            if n is not None and b.shape == n.shape:
                tb = torch.from_numpy(np.copy(b)).float()
                tn = torch.from_numpy(np.copy(n)).float()
                diffs.append(tn - tb)
            else:
                diffs.append(None)
        return diffs

    def update_from_server(self, **kwargs):
        if not kwargs:
            return
        def _c01(x): return max(0.0, min(1.0, float(x)))
        def _pos(x): return max(0.0, float(x))
        def _pos_eps(x): return max(1e-6, float(x))
        spec = {
            "n_perm": (int, lambda x: max(1, int(x))),
            "alpha": (float, _c01),
            "ema_decay": (float, _c01),
            "regroup_every": (int, lambda x: max(1, int(x))),
            "beta0": (float, _pos),
            "beta1": (float, _pos),
            "temp0": (float, _pos_eps),
            "temp1": (float, _pos_eps),
            "gamma": (float, _c01),
            "clip_min": (float, _pos),
            "lam": (float, _pos),
            "lam_schedule": (str, str),
            "gamma_schedule": (str, str),
            "normalize_round": (bool, bool),
            "idle_ema": (float, _c01),
            "neutral_value": (float, _pos),
            "strict_equal_groups": (bool, bool),
            "map_best_to_deepest": (bool, bool),
            "aggressive_mode": (bool, bool),
            "intra_mix_eps": (float, _c01),
            "warmup_rounds": (int, lambda x: max(0, int(x))),
            "min_stay_rounds": (int, lambda x: max(0, int(x))),
            "regroup_freeze_after": (int, lambda x: max(0, int(x))),
            "use_target_in_shapley": (bool, bool),
            "additive_utility": (bool, bool),
        }
        for k, v in kwargs.items():
            if k in spec:
                caster, clamp = spec[k]
                try:
                    setattr(self, k, clamp(caster(v)))
                except Exception:
                    pass

    def freeze_values(self, server, value=None):
        v = float(self.neutral_value if value is None else value)
        try:
            proxies = self._collect_all_proxies(server)
            for p in proxies:
                p.value = v
                p.value_ema = v
        except Exception:
            pass

    def evaluate(
        self,
        *,
        current_weights: List[np.ndarray],
        weights_1: List[List[np.ndarray]],
        client_samples: List[int],
        client_ids: List[str],
        server,
        strategy,
        results,
        **kwargs,
    ) -> Dict[str, List[float]]:
        self._ensure_memory_defaults()
        rnd = int(kwargs.get("round_idx", -1))

        try:
            _gm = getattr(self, "_group_map", None)
            if _gm:
                _px = self._collect_all_proxies(server)
                _mismatch = [p for p in _px if p.cid in _gm and int(getattr(p, "lid", -1)) != int(_gm[p.cid])]
                if _mismatch:
                    for p in _mismatch:
                        p.lid = int(_gm[p.cid])
                        rec = self.mem.get(p.cid, None)
                        if rec is not None:
                            rec["lid"] = int(p.lid)
                    print(f"[OWEN-GROUP-RESTORE][rnd {rnd}] re-applied checkpointed group map to "
                          f"{len(_mismatch)}/{len(_px)} proxies (chunk-resume had reset lids to cid%G stripes)")
        except Exception as _gre:
            logger.warning(f"[OWEN-GROUP-RESTORE][rnd {rnd}] failed: {_gre} (continuing with current lids)")

        if __import__("os").environ.get("SNOWFL_OWEN_RESUME_RESEED", "1") == "1":
            try:
                _vm = getattr(self, "last_values_map", None) or getattr(strategy, "_owen_values", None) or {}
                _neu = float(self.neutral_value)
                if _vm and any(abs(float(v) - _neu) > 1e-9 for v in _vm.values()):
                    _px = self._collect_all_proxies(server)
                    _creation = (1.0 / max(1, len(_px)))
                    _rs = [p for p in _px
                           if str(p.cid) in _vm
                           and (abs(float(getattr(p, "value", _neu)) - _neu) <= 1e-9
                                or abs(float(getattr(p, "value", _neu)) - _creation) <= 1e-6)
                           and abs(float(_vm[str(p.cid)]) - _neu) > 1e-9]
                    if len(_rs) >= max(2, len(_px) // 2):
                        for p in _rs:
                            p.value = float(_vm[str(p.cid)])
                            p.value_ema = float(_vm[str(p.cid)])
                        print(f"[OWEN-VALUE-RESTORE][rnd {rnd}] reseeded {len(_rs)}/{len(_px)} neutral "
                              f"proxies from checkpointed values (chunk-resume had wiped p.value to 1.0)")
            except Exception as _vre:
                logger.warning(f"[OWEN-VALUE-RESTORE][rnd {rnd}] failed: {_vre} (continuing neutral)")

        try:
            total_rounds = int(getattr(server.ckp.config.app.args, "global_rounds", 200))
        except Exception:
            total_rounds = 200
        prog = 0.0 if rnd < 0 else max(0.0, min(1.0, rnd / max(1, total_rounds)))

        BETA = float(self.beta0) + (float(self.beta1) - float(self.beta0)) * prog
        TEMP = float(self.temp0) + (float(self.temp1) - float(self.temp0)) * prog

        if self.lam_schedule == "linear":
            LAM = float(self.lam) * (1.0 - prog)
        else:
            LAM = float(self.lam)
        LAM = max(float(getattr(self, "lam_min", 0.02)), LAM)
        if rnd <= 5 or rnd % 25 == 0:
            logger.info(f"[rnd {rnd}] lam_schedule={self.lam_schedule} cv.lam={float(self.lam):.4f} LAM_used={LAM:.4f}")

        if self.gamma_schedule == "linear_up":
            GAM = float(self.gamma) * min(1.0, prog)
        elif self.gamma_schedule == "linear_down":
            GAM = float(self.gamma) * (1.0 - prog)
        else:
            GAM = float(self.gamma)
        _g_env = __import__("os").environ.get("SNOWFL_OWEN_GAMMA")
        if _g_env not in (None, ""):
            GAM = float(_g_env)

        alpha     = float(self.alpha)
        clip_min  = float(self.clip_min)
        ema_decay = float(self.ema_decay)
        neutral   = float(self.neutral_value)

        if rnd <= 5 or rnd % 25 == 0:
            logger.info(
                f"[rnd {rnd}][CONFIG-DUMP] "
                f"lam={float(self.lam):.4f}({self.lam_schedule})/LAM_used={LAM:.4f} | "
                f"gamma={float(self.gamma):.4f}({self.gamma_schedule})/GAM_used={float(GAM):.4f} | "
                f"temp0={float(self.temp0):.3f} temp1={float(self.temp1):.3f}/TEMP_used={float(TEMP):.3f} | "
                f"beta0={float(self.beta0):.3f} beta1={float(self.beta1):.3f}/BETA_used={float(BETA):.3f} | "
                f"alpha={float(self.alpha):.3f} clip_min={float(self.clip_min):.4f} stale_hl={int(self.stale_half_life)} | "
                f"normalize_round={bool(self.normalize_round)} ema_decay={float(self.ema_decay):.3f} idle_ema={float(self.idle_ema):.3f} | "
                f"regroup_every={int(self.regroup_every)} min_stay={int(self.min_stay_rounds)} warmup={int(self.warmup_rounds)} n_perm={int(self.n_perm)} | "
                f"strict_eq={bool(self.strict_equal_groups)} map_best_deepest={bool(self.map_best_to_deepest)} use_target={bool(self.use_target_in_shapley)} aggressive={bool(self.aggressive_mode)} | "
                f"sim={self.similarity} intra_mix_eps={float(self.intra_mix_eps):.3f} | "
                f"runtime_owen_sched={getattr(self, 'runtime_owen_schedule', 'na')} prog={prog:.4f}"
            )

        send_full_local_state = False
        try:
            send_full_local_state = bool(getattr(strategy.ckp.config.app.args, "send_full_local_state", False))
        except Exception:
            pass

        if send_full_local_state:
            try:
                max_full = max(len(v) for v in getattr(strategy, 'exit_full_sd_keys', {}).values())
                L = max_full
            except Exception:
                L = len(current_weights)
        else:
            L = len(current_weights)

        ref_numels = [int(np.prod(np.asarray(w.shape))) for w in current_weights]
        current_params_obj = weights_to_parameters(current_weights)

        send_full_local_state = False
        try:
            send_full_local_state = bool(getattr(strategy.ckp.config.app.args, "send_full_local_state", False))
        except Exception:
            pass

        sel_by_exit: Dict[int, List[int]] = {}
        try:
            for e in range(int(getattr(strategy, "no_of_exits", 1))):
                if send_full_local_state:
                    full_keys = getattr(strategy, 'exit_full_sd_keys', {}).get(e, [])
                    if full_keys:
                        s = list(range(len(full_keys)))
                    else:
                        s = None
                else:
                    s = strategy.get_trainable_indices_for_exit(e)
                if s:
                    sel_by_exit[e] = list(map(int, s))
        except Exception:
            pass

        def _client_exit(cid: str) -> int:
            try:
                if hasattr(strategy, "clients_exit") and cid in strategy.clients_exit:
                    return int(strategy.clients_exit[cid])
            except Exception:
                pass
            try:
                return int(cid) % max(1, int(getattr(strategy, "no_of_exits", 1)))
            except Exception:
                return 0

        updates: List[List[Optional[torch.Tensor]]] = []
        zero_clients = 0
        zero_details: List[str] = []

        for k, local_list in enumerate(weights_1):
            cid = client_ids[k]
            exit_i = _client_exit(cid)

            base_list = None
            try:
                if hasattr(strategy, 'get_sent_weights_for_client'):
                    base_list = strategy.get_sent_weights_for_client(cid)
                if base_list is None:
                    base_list = strategy.get_personalized_exit_weights(exit_i, current_params_obj)
            except Exception:
                base_list = None

            sel = sel_by_exit.get(exit_i)
            sel_ok = sel is not None and isinstance(sel, list)

            upd: List[Optional[torch.Tensor]] = [None] * L
            reason = None

            if base_list is None or not sel_ok:
                reason = "no-personalized-baseline-or-selector"
            elif len(local_list) != len(base_list):
                reason = f"selector/payload-len-mismatch(sel={len(sel)}, base={len(base_list)}, payload={len(local_list)})"
            elif len(sel) != len(local_list):
                reason = f"selector/payload-len-mismatch(sel={len(sel)}, payload={len(local_list)})"
            else:
                all_zero = True
                for j, gidx in enumerate(sel):
                    if gidx is None or gidx < 0 or gidx >= L:
                        continue
                    base_np = base_list[j]
                    new_np  = local_list[j]
                    if base_np is None or new_np is None:
                        continue
                    b_shape = np.asarray(base_np).shape
                    n_shape = np.asarray(new_np).shape
                    if b_shape != n_shape:
                        if reason is None:
                            reason = f"shape-mismatch@{j} base={b_shape} new={n_shape}"
                        continue
                    b = torch.from_numpy(np.copy(base_np)).float()
                    n = torch.from_numpy(np.copy(new_np)).float()
                    d = n - b
                    if float(d.abs().sum().item()) > 0.0:
                        all_zero = False
                    upd[gidx] = d
                if all_zero and reason is None:
                    reason = "all-zero-on-selected"

            is_zero = True
            for t in upd:
                if t is None:
                    continue
                if float(t.abs().sum().item()) > 0.0:
                    is_zero = False
                    break
            if is_zero:
                zero_clients += 1
                zero_details.append(f"cid={cid}:{reason or 'all-none-after-mapping'}")

            updates.append(upd)

        if zero_clients > 0:
            logger.info(
                f"[OwenMC][rnd {rnd}] zero-delta slice clients={zero_clients}/{len(updates)} "
                f"(trainables L={L}, selector={'ok' if sel_by_exit else 'none'})"
            )
            for msg in zero_details[:8]:
                logger.info(f"[OwenMC][rnd {rnd}] zero-delta reason {msg}")

        flat_raw_slice = [self._flatten_pad(u, ref_numels) for u in updates]
        D = int(flat_raw_slice[0].numel()) if flat_raw_slice else 0

        _fix2 = __import__("os").environ.get("SNOWFL_OWEN_FIX2", "0") == "1"
        _fix2a = _fix2 and __import__("os").environ.get("SNOWFL_OWEN_FIX2_ALLOC", "1") == "1"
        _headslice = __import__("os").environ.get("SNOWFL_OWEN_HEADSLICE", "0") == "1"
        _head_idx = None
        if _headslice or __import__("os").environ.get("SNOWFL_OWEN_GV_HEADSLICE", "0") == "1":
            try:
                _gk2 = list(getattr(strategy, "global_sd_keys", []) or [])
                if _gk2 and len(_gk2) == len(ref_numels) and D > 0:
                    _off2 = 0; _hi = []
                    for _k2, _m2 in zip(_gk2, ref_numels):
                        if str(_k2).startswith("exit_heads."):
                            _hi.extend(range(_off2, _off2 + int(_m2)))
                        _off2 += int(_m2)
                    if _hi:
                        _head_idx = torch.as_tensor(_hi, dtype=torch.long)
            except Exception:
                _head_idx = None
        if _fix2 or _headslice:
            logger.info(f"[OWEN-FIX2][rnd {rnd}] ACTIVE fix2={_fix2} headslice={_headslice} "
                        f"(head_dim={0 if _head_idx is None else int(_head_idx.numel())}/{D}): paper-faithful "
                        f"min-max within-tier norm + EMA stability. data-free.")

        _cm_off = (__import__("os").environ.get("SNOWFL_OWEN_NO_COMMON_MODE", "0") == "1")
        if (not _cm_off) and getattr(self, "sim_center_common_mode", True) and len(flat_raw_slice) >= 3:
            _X = torch.stack(flat_raw_slice, dim=0)
            _mu = _X.mean(dim=0)
            _energy = float((_X * _X).sum(dim=1).mean().item())
            _frac = float((_mu * _mu).sum().item()) / (_energy + 1e-12)
            _gate = float(getattr(self, "sim_center_frac", 0.6))
            if _frac >= _gate:
                flat_raw_slice = [v - _mu for v in flat_raw_slice]
                logger.info(f"[OwenMC][rnd {rnd}] COMMON-MODE REMOVED (raw): frac={_frac:.3f}>={_gate} N={_X.shape[0]} ||mean||={float(_mu.norm()):.3f} -> de-collinearized (ViT regime)")
            elif rnd <= 3 or rnd % 25 == 0:
                logger.info(f"[OwenMC][rnd {rnd}] common-mode kept (raw): frac={_frac:.3f}<{_gate} (diverse deltas; CIFAR/GRU/FEMNIST, no change)")

        scales = self._layer_rms(updates)
        flat_white_slice = [
            self._whiten_flat(v, ref_numels, scales) for v in flat_raw_slice
        ] if (flat_raw_slice and getattr(self, "sim_whiten", True)) else flat_raw_slice

        try:
            for cid, v in zip(client_ids, flat_raw_slice):
                if float(v.abs().sum().item()) == 0.0:
                    n_i = int(max(1, int(client_samples[client_ids.index(cid)])))
                    logger.info(f"[OwenMC] storing ZERO vec for cid={cid} (round={rnd}, n={n_i})")
        except Exception:
            pass

        slice_proxies = [p for p, _ in results]
        self._update_memory(slice_proxies, flat_raw_slice, client_samples, client_ids, rnd)

        t_hat_raw = None
        t_hat_white = None

        target_raw = None
        try:
            w2 = kwargs.get("weights_2", None)
            if w2 is not None:
                cur = torch.cat([torch.from_numpy(np.copy(w)).float().flatten() for w in current_weights], dim=0)
                total = int(cur.numel())
                if total == int(sum(int(np.asarray(x).size) for x in w2)):
                    new = torch.cat([torch.from_numpy(np.copy(w)).float().flatten() for w in w2], dim=0)
                    target_raw = (new - cur).view(-1).float()
        except Exception:
            target_raw = None

        if __import__("os").environ.get("SNOWFL_OWEN_VALTARGET", "0") == "1" and hasattr(strategy, "compute_owen_val_grad"):
            try:
                _vg = strategy.compute_owen_val_grad()
                if _vg is not None:
                    _vgt = torch.from_numpy(np.asarray(_vg)).float().view(-1)
                    if target_raw is not None and target_raw.numel() == _vgt.numel():
                        _cn = float(target_raw.norm(p=2)); _gn = float(_vgt.norm(p=2))
                        _cos = float(torch.dot(target_raw, _vgt).item() / (_cn * _gn + 1e-12)) if _cn > 0 and _gn > 0 else float("nan")
                        logger.info(f"[OWEN-VALTARG][rnd {rnd}] cos(consensus, val_grad)={_cos:.3f} "
                                    f"(HIGH=>c10-like win-preserved, LOW=>c100 retargeted); D={_vgt.numel()}")
                    else:
                        logger.info(f"[OWEN-VALTARG][rnd {rnd}] using val-grad target (consensus len "
                                    f"{0 if target_raw is None else target_raw.numel()} vs {_vgt.numel()})")
                    target_raw = _vgt
            except Exception as _vte:
                logger.warning(f"[OWEN-VALTARG][rnd {rnd}] failed: {_vte} -> consensus target kept")

        def _unit(v: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if not isinstance(v, torch.Tensor) or v.numel() == 0:
                return None
            n = v.norm(p=2)
            return (v / (n + 1e-12)) if n.item() > 0 else None

        if target_raw is None:
            s = torch.tensor([max(1, int(x)) for x in client_samples], dtype=torch.float32)
            s = s / (s.sum() + 1e-12)
            T_raw = torch.stack(flat_raw_slice, dim=0) if flat_raw_slice else torch.zeros(0)
            t_raw = (s[:, None] * T_raw).sum(dim=0) if T_raw.numel() > 0 else None
            t_hat_raw = _unit(t_raw)
        else:
            t_hat_raw = _unit(target_raw)

        if getattr(self, "sim_whiten", True) and D > 0:
            if target_raw is not None and target_raw.numel() == D:
                t_white = self._whiten_flat(target_raw, ref_numels, scales)
                t_hat_white = _unit(t_white)
            else:
                s = torch.tensor([max(1, int(x)) for x in client_samples], dtype=torch.float32)
                s = s / (s.sum() + 1e-12)
                T_w = torch.stack(flat_white_slice, dim=0) if flat_white_slice else torch.zeros(0)
                t_white = (s[:, None] * T_w).sum(dim=0) if T_w.numel() > 0 else None
                t_hat_white = _unit(t_white)

        prev = getattr(self, "_tgt_ema", None)
        base = t_hat_white if t_hat_white is not None else t_hat_raw
        if isinstance(prev, torch.Tensor) and base is not None and prev.numel() == base.numel():
            if float(torch.dot(prev, base).item()) < 0.0:
                base = -base
        if base is not None:
            ema_decay_eff = max(0.5, float(ema_decay))
            if isinstance(prev, torch.Tensor) and prev.numel() == base.numel():
                base = ema_decay_eff * prev + (1.0 - ema_decay_eff) * base
                base = _unit(base)
            self._tgt_ema = base
            if t_hat_white is None and base is not None:
                t_hat_white = base

        try:
            if (__import__("os").environ.get("SNOWFL_OWEN_REGIME_PROBE", "1") == "1"
                    and flat_raw_slice and len(flat_raw_slice) >= 2):
                _gk = list(getattr(strategy, "global_sd_keys", []) or [])
                _rho_ll = _rho_full = float("nan"); _hd = 0
                if _gk and len(_gk) == len(ref_numels):
                    _off = 0; _hidx = []
                    for _k, _m in zip(_gk, ref_numels):
                        if str(_k).startswith("exit_heads."):
                            _hidx.extend(range(_off, _off + int(_m)))
                        _off += int(_m)
                    _hd = len(_hidx)
                    def _rho(sel):
                        _acc = None; _n = 0
                        for _v in flat_raw_slice:
                            _s = _v[sel] if sel is not None else _v
                            _nn = float(_s.norm(p=2))
                            if _nn > 1e-12:
                                _u = _s / _nn
                                _acc = _u.clone() if _acc is None else (_acc + _u); _n += 1
                        if _acc is None or _n == 0: return float("nan")
                        return float((_acc / _n).norm(p=2).item() ** 2)
                    _K = len(flat_raw_slice)
                    if _hidx:
                        _hsel = torch.as_tensor(_hidx, dtype=torch.long, device=flat_raw_slice[0].device)
                        _rho_ll = _rho(_hsel)
                    _rho_full = _rho(None)
                    _q = (_rho_ll / _rho_full) if (_rho_ll == _rho_ll and _rho_full and _rho_full > 1e-9) else float("nan")
                    _s_t = float("nan")
                    if _q == _q:
                        _mu = float(__import__("os").environ.get("SNOWFL_OWEN_ADAPT_EMA", "0.9"))
                        _kap = float(__import__("os").environ.get("SNOWFL_OWEN_ADAPT_KAPPA", "12"))
                        _qstar = float(__import__("os").environ.get("SNOWFL_OWEN_ADAPT_QSTAR", "0.90"))
                        _prev = getattr(self, "_q_head_ema", None)
                        _ema = _q if _prev is None else (_mu * float(_prev) + (1.0 - _mu) * _q)
                        self._q_head_ema = _ema
                        import math as _m2
                        _s_t = -_m2.tanh(_kap * (_ema - _qstar))
                        self._owen_s_t = _s_t
                    print(f"[OWEN-REGIME][rnd {rnd}] rho_head={_rho_ll:.4f} rho_full={_rho_full:.4f} "
                          f"q=rho_head/rho_full={_q:.4f} s_t={_s_t:+.3f} K={_K} head_dim={_hd} "
                          f"(LOW q=specialist->conform s_t>0, HIGH q=generalist->anti-conform s_t<0)")
        except Exception as _rpe:
            pass

        try:
            warmup = int(getattr(self, "warmup_rounds", 0))
            regroup_every = int(getattr(self, "regroup_every", 1))
            do_regroup = (rnd >= warmup) and ((regroup_every <= 1) or (rnd % regroup_every == 0))
            _freeze_after = int(getattr(self, "regroup_freeze_after", 0) or 0)
            if _freeze_after > 0 and rnd >= _freeze_after:
                do_regroup = False
            if __import__("os").environ.get("SNOWFL_FIX_TIERS", "0") == "1":
                do_regroup = False
        except Exception:
            do_regroup = True
        LOG_THIS_ROUND = bool(getattr(self, "_log_hparams", False)) and bool(do_regroup)

        if LOG_THIS_ROUND:
            mem_cov = sum(1 for _cid, rec in getattr(self, "mem", {}).items() if rec is not None)
            logger.info(
                f"[OwenMC][rnd {rnd}] slice.N={len(client_ids)} fleet.N={len(self._collect_all_proxies(server))} "
                f"mem.cov={mem_cov} D={D} t_hat_raw={'ok' if t_hat_raw is not None else 'none'} "
                f"t_hat_white={'ok' if t_hat_white is not None else 'none'} "
                f"beta={BETA:.3f} temp={TEMP:.3f} gamma={GAM:.3f} lam_eff={LAM:.3f}"
            )

        old_lam = float(self.lam)
        self.lam = float(LAM)

        proxies_all = self._collect_all_proxies(server)

        mem_cov_by_lid = self._count_mem_cov_by_lid(proxies_all)
        try:
            ms, zc = {}, {}
            for p in proxies_all:
                lid = int(getattr(p, "lid", 0))
                rec = self.mem.get(p.cid, None)
                if rec is None or "flat" not in rec:
                    continue
                v = rec["flat"].view(-1).float()
                ms[lid] = ms.get(lid, 0.0) + float(v.abs().sum().item())
                zc[lid] = zc.get(lid, 0) + int(v.abs().sum().item() == 0.0)
            memo = {lid: f"{{cnt:{mem_cov_by_lid.get(lid,0)},zero:{zc.get(lid,0)},naninf:0,mass_abs:{ms.get(lid,0.0):.1f}}}"
                    for lid in sorted(set(list(ms.keys()) + list(mem_cov_by_lid.keys())))}
            logger.info(f"[OwenMC][rnd {rnd}] mem_stats_by_lid={{{', '.join(f'{k}:{v}' for k,v in memo.items())}}}")
        except Exception:
            pass

        group_rep = self._fleet_group_reps_from_memory(
            server,
            flat_deltas_raw=flat_raw_slice,
            client_samples=client_samples,
            client_ids=client_ids,
            results=results,
            rnd=rnd,
        )

        try:
            rep_stats_fix = {lid: group_rep[lid].norm().item() for lid in group_rep}
            rep_stats = {
                lid: (
                    group_rep[lid].norm().item(),
                    (float(torch.dot(group_rep[lid], t_hat_raw).item())
                    if (t_hat_raw is not None and group_rep[lid].numel() == (t_hat_raw.numel() if isinstance(t_hat_raw, torch.Tensor) else 0)) else 0.0),
                )
                for lid in group_rep
            }
            logger.info(f"[OwenMC][rnd {rnd}] rep_stats_fix [‖rep‖]: {rep_stats_fix}")
            logger.info(f"[OwenMC][rnd {rnd}] mem_cov_by_lid={mem_cov_by_lid}")
            logger.info(f"[OwenMC][rnd {rnd}] rep_stats [‖rep‖, align_raw]: {rep_stats}")
        except Exception:
            pass

        self._inject_group_prior(group_rep, t_hat_raw, proxies_all, eps_scale=1e-4)

        try:
            abs_mass = {lid: float(group_rep[lid].abs().sum().item()) for lid in group_rep}
            norms    = {lid: float(group_rep[lid].norm().item()) for lid in group_rep}
            logger.info(f"[OwenMC][rnd {rnd}] rep_audit mass_abs≈{abs_mass} ; rep_norms={norms} "
                        f"(lam_eff={LAM:.3f}, hl={float(getattr(self,'stale_half_life',20)):.1f})")
        except Exception:
            pass

        t_for_shap = t_hat_raw if getattr(self, "use_target_in_shapley", True) else None
        if __import__("os").environ.get("SNOWFL_OWEN_GV_HEADSLICE", "0") == "1" and _head_idx is not None:
            try:
                group_rep = {lid: (v[_head_idx] if (isinstance(v, torch.Tensor) and v.numel() == D) else v)
                             for lid, v in group_rep.items()}
                if isinstance(t_for_shap, torch.Tensor) and t_for_shap.numel() == D:
                    t_for_shap = t_for_shap[_head_idx]
                logger.info(f"[OWEN-GV-HEADSLICE][rnd {rnd}] group reps+target sliced to head (dim {int(_head_idx.numel())}/{D})")
            except Exception as _gse:
                logger.warning(f"[OWEN-GV-HEADSLICE][rnd {rnd}] skipped: {_gse}")
        _val_util_fn = None
        try:
            import os as _os_vu
            if _os_vu.environ.get("SNOWFL_OWEN_VAL_UTIL", "") == "1" and hasattr(strategy, "owen_val_utility"):
                strategy._ovu_group_wsum = dict(getattr(self, "_rep_wsum", {}) or {})
                if hasattr(strategy, "_owen_val_util_reset"):
                    strategy._owen_val_util_reset(rnd)
                _val_util_fn = strategy.owen_val_utility
                logger.info(f"[rnd {rnd}] SNOWFL_OWEN_VAL_UTIL=1 -> Owen utility = -server_val_loss(aggregate(S)) "
                            f"[avg-delta wsum={ {k: round(v,1) for k, v in (getattr(self, '_rep_wsum', {}) or {}).items()} } base=U(empty) signed-marginals]")
        except Exception as _e:
            logger.warning(f"[rnd {rnd}] val-loss utility wiring skipped: {_e}")
            _val_util_fn = None
        g_shap = self._group_shapley_from_rep(group_rep, t_for_shap, lam=LAM,
                                              seed=(None if rnd < 0 else rnd),
                                              coalition_utility_fn=_val_util_fn)
        try:
            phi_vals = np.array([g_shap[g] for g in sorted(g_shap)])
            neg_cnt = int((phi_vals < 0).sum())
            logger.info(f"[OwenMC][rnd {rnd}] Shapley per-group: {g_shap} "
                        f"(mean={phi_vals.mean():.4f}, std={phi_vals.std():.4f}, neg={neg_cnt})")
        except Exception:
            pass

        self.lam = old_lam

        proxies_all = self._collect_all_proxies(server)
        self._ensure_value_defaults(server)
        prev_vals_all = [float(getattr(p, "value", self.neutral_value)) for p in proxies_all]

        def _mem_vec(cid: str) -> torch.Tensor:
            rec = self.mem.get(cid, None)
            if rec is None or D <= 0:
                return torch.zeros(max(1, D), dtype=torch.float32)
            v = rec["flat"].float().view(-1)
            n = int(v.numel())
            if n == D:
                return v
            if n < D:
                return torch.nn.functional.pad(v, (0, D - n))
            return v[:D]

        def _mem_n(cid: str) -> int:
            rec = self.mem.get(cid, None)
            return int(max(1, int(rec.get("n", 1)))) if rec is not None else 1

        members_by_lid: Dict[int, List[Any]] = {}
        for p in proxies_all:
            members_by_lid.setdefault(int(getattr(p, "lid", 0)), []).append(p)

        flat_thresh = float(getattr(self, "intra_flat_thresh", 1e-4))

        new_values: Dict[str, float] = {}
        for lid, plist in members_by_lid.items():
            if not plist:
                continue

            sim_kind = str(getattr(self, "similarity", "cosine")).lower()
            _diag = (rnd <= 5) or (rnd % 25 == 0)
            Vs_w, Ns, is_cold = [], [], []
            _mean_before, _mean_after = [], []
            for p in plist:
                v_raw = _mem_vec(p.cid)
                cold = bool(v_raw.norm(p=2).item() < 1e-10)
                is_cold.append(cold)
                if _headslice and _head_idx is not None:
                    v_w = v_raw[_head_idx]
                else:
                    v_w = self._whiten_flat(v_raw, ref_numels, scales) if getattr(self, "sim_whiten", True) else v_raw
                if _diag and not cold:
                    _mean_before.append(float(v_w.mean().item()))
                if sim_kind == "pearson" and not cold:
                    v_w = v_w - v_w.mean()
                if _diag and not cold:
                    _mean_after.append(float(v_w.mean().item()))
                v_w = v_w / (v_w.norm(p=2) + 1e-12)
                Vs_w.append(v_w)
                Ns.append(_mem_n(p.cid))
            X = torch.stack(Vs_w, dim=0) if len(Vs_w) > 0 else torch.zeros(0, max(1, D))
            m_rows = X.shape[0]
            cold_mask = torch.tensor(is_cold, dtype=torch.bool) if is_cold else torch.zeros(0, dtype=torch.bool)
            _n_cold = int(cold_mask.sum().item()) if cold_mask.numel() > 0 else 0

            S = (X @ X.T).clamp(min=-1.0, max=1.0) if m_rows > 0 else torch.zeros(0, 0)
            if m_rows > 1:
                off_sum = S.sum(dim=1) - torch.diag(S)
                c_pair = off_sum / float(m_rows - 1)
            else:
                c_pair = S.mean(dim=1) if m_rows > 0 else torch.zeros(0)

            _n_anti = int((c_pair < 0).sum().item()) if c_pair.numel() > 0 else 0
            c_pair_pos = torch.clamp(c_pair, min=0.0)
            c_diversity = 1.0 - c_pair_pos

            _warm_mean_used = None
            if cold_mask.any() and (~cold_mask).any() and c_diversity.numel() > 0:
                warm_mean = float(c_diversity[~cold_mask].mean().item())
                _warm_mean_used = warm_mean
                c_diversity = c_diversity.clone()
                c_diversity[cold_mask] = warm_mean

            if _diag:
                _bm = float(np.mean(_mean_before)) if _mean_before else 0.0
                _am = float(np.mean(_mean_after)) if _mean_after else 0.0
                logger.info(
                    f"[rnd {rnd}][lid {lid}] sim={sim_kind} "
                    f"members={m_rows} cold={_n_cold} anti_aligned={_n_anti} "
                    f"v_mean_before={_bm:.5f} v_mean_after={_am:.5f} "
                    f"warm_mean_for_cold={'na' if _warm_mean_used is None else f'{_warm_mean_used:.4f}'} "
                    f"c_pair_min={float(c_pair.min().item()) if c_pair.numel()>0 else 0:.3f} "
                    f"c_pair_max={float(c_pair.max().item()) if c_pair.numel()>0 else 0:.3f} "
                    f"c_diversity_mean={float(c_diversity.mean().item()) if c_diversity.numel()>0 else 0:.3f}"
                )

            if t_hat_white is not None and m_rows > 0:
                if sim_kind == "pearson":
                    _t_pre_mean = float(t_hat_white.mean().item())
                    _t_for_align = t_hat_white - t_hat_white.mean()
                    _t_for_align = _t_for_align / (_t_for_align.norm(p=2) + 1e-12)
                    if _diag:
                        logger.info(f"[rnd {rnd}][lid {lid}] target mean-centered for pearson: t_pre_mean={_t_pre_mean:.5f}")
                else:
                    _t_for_align = t_hat_white
                if _headslice and _head_idx is not None and _t_for_align.numel() == D:
                    _t_for_align = _t_for_align[_head_idx]
                    _t_for_align = _t_for_align / (_t_for_align.norm(p=2) + 1e-12)
                c_targ = (X @ _t_for_align.view(-1)).clamp(min=0.0)
            else:
                c_targ = torch.zeros_like(c_diversity)

            _adaptive_on = __import__("os").environ.get("SNOWFL_OWEN_ADAPTIVE", "0") == "1"
            if _fix2a:
                def _mm(_x):
                    if _x.numel() == 0:
                        return _x
                    _lo = float(_x.min().item()); _hi = float(_x.max().item())
                    return (_x - _lo) / (_hi - _lo + 1e-8) if _hi > _lo else torch.zeros_like(_x)
                _gam2 = float(__import__("os").environ.get("SNOWFL_OWEN_GAMMA", str(float(GAM))))
                c = (1.0 - _gam2) * _mm(torch.relu(c_diversity)) + _gam2 * _mm(c_targ)
            elif getattr(self, "aggressive_mode", False):
                c = torch.relu(c_targ)
            elif _adaptive_on and hasattr(self, "_owen_s_t"):
                _s = float(getattr(self, "_owen_s_t", 1.0))
                _ct = c_targ
                if _ct.numel() > 0:
                    _ctc = _ct - float(_ct.mean().item())
                    _a_eff = torch.relu(_s * _ctc)
                else:
                    _a_eff = _ct
                c = torch.relu(c_diversity) * (1.0 - float(GAM)) + _a_eff * float(GAM)
                if _diag:
                    logger.info(f"[OWEN-ADAPTIVE][rnd {rnd}][lid {lid}] s_t={_s:+.3f} "
                                f"({'CONFORM' if _s>0.15 else ('ANTI-CONFORM' if _s<-0.15 else 'neutral')}) "
                                f"applied to centered alignment")
            elif (__import__("os").environ.get("SNOWFL_OWEN_ANTICONF", "0") == "1"
                  or __import__("os").environ.get("SNOWFL_OWEN_UNIVERSAL", "0") == "1"):
                _ct = c_targ
                if _ct.numel() > 0:
                    _anti = torch.relu(float(_ct.max().item()) - _ct)
                else:
                    _anti = _ct
                c = torch.relu(c_diversity) * (1.0 - float(GAM)) + _anti * float(GAM)
                if _diag:
                    logger.info(f"[OWEN-ANTICONF][rnd {rnd}][lid {lid}] inverted alignment term "
                                f"(reward low-conformity/rare-class); c_targ_cv="
                                f"{float(_ct.std()/(_ct.mean().abs()+1e-9)) if _ct.numel()>1 else 0:.2f}")
            else:
                c = torch.relu(c_diversity) * (1.0 - float(GAM)) + c_targ * float(GAM)

            c_std = float(c.std().item()) if c.numel() > 0 else 0.0
            c_mean = float(c.mean().item()) if c.numel() > 0 else 0.0
            _owen_cv = c_std / (abs(c_mean) + 1e-8)
            _owen_cv_thr = float(__import__("os").environ.get("SNOWFL_OWEN_FLAT_CV", "0.05") or "0.05")
            _flat_fallback_fired = False
            if c.numel() > 0 and (c_std < flat_thresh or (_owen_cv_thr > 0.0 and _owen_cv < _owen_cv_thr)):
                _flat_fallback_fired = True
                c = torch.ones_like(c)
            if _diag:
                logger.info(
                    f"[FLAT-CV][rnd {rnd}][lid {lid}] c_std={c_std:.6f} c_mean={c_mean:.6f} "
                    f"cv={_owen_cv:.4f} (abs_thr={flat_thresh:.4f} cv_thr={_owen_cv_thr:.3f}) "
                    f"flat_fallback={'FIRED->uniform' if _flat_fallback_fired else 'no'}"
                )

            s = torch.tensor([max(1, int(n)) for n in Ns], dtype=torch.float32)
            s = s / (s.sum() + 1e-12)

            if _fix2a:
                def _mmz(_x):
                    if _x.numel() == 0:
                        return _x
                    _lo = float(_x.min().item()); _hi = float(_x.max().item())
                    return (_x - _lo) / (_hi - _lo + 1e-8) if _hi > _lo else torch.zeros_like(_x)
                _t2 = float(__import__("os").environ.get("SNOWFL_OWEN_FIX2_TEMP", "0.4") or "0.4")
                z = c + float(alpha) * _mmz(torch.log(s + 1e-8))
                w = torch.softmax(z / max(1e-6, _t2), dim=0)
            else:
                z = float(BETA) * c + alpha * torch.log(s + 1e-8)
                w = torch.softmax(z / max(1e-6, float(TEMP)), dim=0)
            w = torch.clamp(w, min=clip_min)
            w = w / w.sum()

            eps = getattr(self, "intra_mix_eps", 0.05)
            m_w = w.numel()
            if m_w > 0:
                w = (1.0 - eps) * w + eps * (torch.ones_like(w) / m_w)
                w = w / w.sum()
            gv = float(g_shap.get(lid, 0.0))
            _tn_mode = __import__("os").environ.get("SNOWFL_OWEN_TIER_NORM", "0")
            if _tn_mode == "1":
                _gv_raw = gv
                gv = 1.0
                try:
                    print(f"[OWEN-TIER-NORM][rnd {rnd}] lid={lid} gv_raw={_gv_raw:.3f} -> gv=1.0 "
                          f"(cross-tier magnitude removed; intra-tier w only)")
                except Exception:
                    pass
            elif _tn_mode == "2":
                _gv_raw = gv
                gv = float(max(1, int((~cold_mask).sum().item()) if cold_mask.numel() == len(plist) else len(plist)))
                if rnd <= 3 or rnd % 20 == 0:
                    logger.info(f"[OWEN-TIER-NORM2][rnd {rnd}] lid={lid} gv_raw={_gv_raw:.3f} -> gv={gv:.0f} (share relative to an equal share among members with a stored update)")
            for idx, p in enumerate(plist):
                new_values[p.cid] = gv * float(w[idx])

            try:
                _n_t = int(w.numel())
                if _n_t > 0:
                    _wmin = float(w.min().item())
                    _wmax = float(w.max().item())
                    _wr = (_wmax / _wmin) if _wmin > 1e-12 else float("inf")
                    _effK = 1.0 / float((w * w).sum().item())
                    logger.info(
                        f"[OWEN-VAL-TIER][rnd {rnd}] lid={lid} TEMP={float(TEMP):.4g} n={_n_t} "
                        f"w_ratio(max/min)={_wr:.2f} effK={_effK:.2f} "
                        f"flat_fallback={bool(_flat_fallback_fired)}"
                    )
            except Exception:
                pass

            if LOG_THIS_ROUND:
                eff_k = 1.0 / float((w * w).sum().item()) if w.numel() > 0 else 0.0
                div_mean = float(torch.relu(c_diversity).mean().item()) if c_diversity.numel() > 0 else 0.0
                targ_mean = float(c_targ.mean().item()) if c_targ.numel() > 0 else 0.0
                logger.info(
                    f"[OwenMC][rnd {rnd}] lid={lid} m={len(plist)} gv={g_shap.get(lid,0.0):.4f} "
                    f"div_mean={div_mean:.4f} targ_mean={targ_mean:.4f} c_std={c_std:.4e} "
                    f"effK={eff_k:.2f} w[min,max]=({float(w.min().item()):.4f},{float(w.max().item()):.4f})"
                )

        _rule = __import__("os").environ.get("SNOWFL_VAL_RULE", "").strip().lower()
        if _rule in ("additive", "norm", "align", "random"):
            _alt: Dict[str, float] = {}
            _pp_r = float(getattr(self, "projection_power", 0.5))
            if _rule == "random":
                _seed_r = int(getattr(self.config, "seed", 0) or 0)
                _rng_r = np.random.default_rng(1000003 * (_seed_r + 1) + max(0, rnd))
                for p in sorted(proxies_all, key=lambda q: int(q.cid)):
                    _alt[p.cid] = float(_rng_r.random()) + 1e-6
            else:
                for p in proxies_all:
                    _vr = _mem_vec(p.cid)
                    _nr = float(_vr.norm(p=2).item())
                    if _nr < 1e-10:
                        continue
                    if _rule == "norm":
                        _alt[p.cid] = _nr
                    elif _rule == "align":
                        if t_hat_white is None:
                            continue
                        _vw = self._whiten_flat(_vr, ref_numels, scales) if getattr(self, "sim_whiten", True) else _vr
                        _vw = _vw / (_vw.norm(p=2) + 1e-12)
                        _alt[p.cid] = max(0.0, float(torch.dot(_vw, t_hat_white.view(-1)).item()))
                    else:
                        _pj = float(torch.dot(_vr, t_hat_raw.view(-1)).item()) if t_hat_raw is not None else 0.0
                        _alt[p.cid] = (max(0.0, _pj) ** _pp_r) + float(LAM) * (_nr ** _pp_r)
            new_values = _alt
            logger.info(f"[VAL-RULE][rnd {rnd}] rule={_rule} scored={len(_alt)}/{len(proxies_all)}")

        _sd_every = int(__import__("os").environ.get("SNOWFL_SHAP_DIAG", "0") or 0)
        _sd_off = int(__import__("os").environ.get("SNOWFL_SHAP_DIAG_OFFSET", "5") or 0)
        _sd_list = [int(x) for x in __import__("os").environ.get("SNOWFL_SHAP_DIAG_ROUNDS", "").split(",") if x.strip().isdigit()]
        if (_sd_list and rnd in _sd_list) or (not _sd_list and _sd_every > 0 and rnd > 0 and (rnd - _sd_off) % _sd_every == 0):
            try:
                self._shapley_diag(strategy, rnd, client_ids, client_samples, updates, flat_raw_slice,
                                   current_weights, ref_numels, scales, t_hat_raw, t_hat_white,
                                   float(LAM), new_values, _client_exit, target_raw)
            except Exception as _sde:
                logger.warning(f"[SHAP-DIAG][rnd {rnd}] failed: {_sde}")

        try:
            _exit_map_corr = getattr(strategy, "clients_exit", {}) or {}
            _xv, _yd = [], []
            for _cid, _val in new_values.items():
                if _cid in _exit_map_corr:
                    _xv.append(float(_val))
                    _yd.append(float(int(_exit_map_corr[_cid])))
            _xa = np.asarray(_xv, dtype=float)
            _ya = np.asarray(_yd, dtype=float)
            if _xa.size >= 2 and np.std(_xa) > 0 and np.std(_ya) > 0:
                def _rank_corr(_u):
                    _o = _u.argsort()
                    _r = np.empty_like(_o, dtype=float)
                    _r[_o] = np.arange(len(_u), dtype=float)
                    _uv, _inv, _cnt = np.unique(_u, return_inverse=True, return_counts=True)
                    _avg = np.bincount(_inv, _r) / _cnt
                    return _avg[_inv]
                _rx = _rank_corr(_xa); _ry = _rank_corr(_ya)
                _sx = (_rx - _rx.mean()) / (_rx.std() + 1e-12)
                _sy = (_ry - _ry.mean()) / (_ry.std() + 1e-12)
                _rho = float(np.mean(_sx * _sy))
            else:
                _rho = float("nan")
            logger.info(
                f"[OWEN-REWARD-CORR][rnd {rnd}] n={_xa.size} "
                f"Spearman(value, assigned_exit_depth)={_rho:.3f} "
                f"(positive => high-value clients in deep tiers)"
            )
        except Exception:
            pass

        vals_tensor = torch.tensor(list(new_values.values()), dtype=torch.float32) if new_values else torch.tensor([])
        scale_used = 1.0
        if getattr(self, "aggressive_mode", False):
            self.normalize_round = False
        if bool(self.normalize_round) and vals_tensor.numel() > 0 and __import__("os").environ.get("SNOWFL_OWEN_TIER_NORM", "0") != "2":
            pos = vals_tensor[vals_tensor > 0]
            scale_used = float(pos.mean().item()) if pos.numel() > 0 else 1.0
            scale_used = max(scale_used, 1e-6)
            if scale_used > 0:
                for k in new_values:
                    new_values[k] /= scale_used
            if rnd <= 5 or rnd % 25 == 0:
                _pre_mean = float(vals_tensor.mean().item()) if vals_tensor.numel()>0 else 0.0
                _pre_max = float(vals_tensor.max().item()) if vals_tensor.numel()>0 else 0.0
                _post_max = float(max(new_values.values())) if new_values else 0.0
                logger.info(
                    f"[rnd {rnd}] normalize_round: scale_used={scale_used:.6g} "
                    f"pos_count={pos.numel()} all_count={vals_tensor.numel()} "
                    f"pre_mean={_pre_mean:.6g} pre_max={_pre_max:.6g} post_max={_post_max:.4f}"
                )

        try:
            if new_values:
                _va = np.array(list(new_values.values()), dtype=float)
                _p5, _p50, _p95 = np.percentile(_va, [5, 50, 95]).tolist()
                _vmin = float(_va.min())
                _ratio = (float(_va.max()) / _vmin) if _vmin > 1e-12 else float("inf")
                logger.info(
                    f"[OWEN-VAL][rnd {rnd}] n={_va.size} mean={_va.mean():.4f} std={_va.std():.4f} "
                    f"min={_vmin:.4f} p5={_p5:.4f} p50={_p50:.4f} p95={_p95:.4f} max={float(_va.max()):.4f} "
                    f"ratio(max/min)={_ratio:.2f}"
                )
        except Exception:
            pass

        if LOG_THIS_ROUND and new_values:
            arr = np.array(list(new_values.values()), dtype=float)
            p5, p50, p95 = np.percentile(arr, [5, 50, 95]).tolist()
            logger.info(
                f"[OwenMC][rnd {rnd}] values: mean={arr.mean():.4f} std={arr.std():.4f} "
                f"min={arr.min():.4f} p5={p5:.4f} median={p50:.4f} p95={p95:.4f} max={arr.max():.4f} "
                f"norm_scale={scale_used:.4f}"
            )

        _n_capped = 0
        import os as _os_pg
        _was_resume_round = bool(getattr(strategy, "_owen_resume_guard", False))
        if _was_resume_round:
            try:
                strategy._owen_resume_guard = False
            except Exception:
                pass
        _skip_persist = None
        if _os_pg.environ.get("SNOWFL_OWEN_RESUME_GUARD", "1") == "1" and _was_resume_round:
            _skip_persist = "resume-transient (first post-resume valuation round)"
        elif _os_pg.environ.get("SNOWFL_OWEN_DEADROUND_FREEZE", "0") == "1":
            try:
                _zeros = sum(1 for v in g_shap.values() if float(v) == 0.0)
                _nvals = sorted(float(v) for v in new_values.values())
                _med = _nvals[len(_nvals) // 2] if _nvals else 0.0
                if _zeros >= max(1, len(g_shap) - 1) or _med == 0.0:
                    _skip_persist = f"dead round (zero-tiers={_zeros}/{len(g_shap)} median_value={_med:.4g})"
            except Exception:
                pass
        if _skip_persist is not None:
            print(f"[OWEN-PERSIST-SKIP][rnd {rnd}] {_skip_persist} -> keeping previous values (no EMA wipe)")
        else:
            _ema_d = float(ema_decay)
            if _fix2:
                _ema_d = max(float(__import__("os").environ.get("SNOWFL_OWEN_FIX2_EMA", "0.8")), _ema_d)
            _participants = set(str(c) for c in client_ids) if _fix2 else None
            _bc = _fix2 and __import__("os").environ.get("SNOWFL_OWEN_FIX2_BC", "0") == "1"
            if _bc and not isinstance(getattr(self, "_fresh_n", None), dict):
                self._fresh_n = {}
            for p in proxies_all:
                if _participants is not None and str(p.cid) not in _participants:
                    continue
                nv = float(new_values.get(p.cid, getattr(p, "value", neutral)))
                if _ema_d > 0.0 and not (_bc and int(self._fresh_n.get(str(p.cid), 0)) == 0):
                    prev = float(getattr(p, "value", neutral))
                    ema  = _ema_d * prev + (1.0 - _ema_d) * nv
                    p.value = ema
                    p.value_ema = ema
                else:
                    p.value = nv
                    p.value_ema = nv
                if _bc:
                    self._fresh_n[str(p.cid)] = int(self._fresh_n.get(str(p.cid), 0)) + 1
            if _bc and (rnd <= 3 or rnd % 20 == 0):
                logger.info(f"[OWEN-FIX2-BC][rnd {rnd}] first fresh score replaces the start value; clients scored so far {sum(1 for v in self._fresh_n.values() if v > 0)}")
        if False and (rnd <= 5 or rnd % 25 == 0) and _n_capped > 0:
            logger.warning(f"[rnd {rnd}] cap fired on {_n_capped} proxies")

        if float(getattr(self, "idle_ema", 0.0)) > 0.0:
            seen = set(new_values.keys())
            idle_k = float(self.idle_ema)
            for p in proxies_all:
                if p.cid in seen:
                    continue
                prev = float(getattr(p, "value", neutral))
                ema  = idle_k * prev + (1.0 - idle_k) * neutral
                p.value = ema
                p.value_ema = ema

        if LOG_THIS_ROUND:
            new_vals_all = [float(getattr(p, "value", self.neutral_value)) for p in proxies_all]
            a = np.asarray(prev_vals_all, dtype=float)
            b = np.asarray(new_vals_all, dtype=float)
            if len(a) == len(b) and len(a) > 0 and np.std(a) > 0 and np.std(b) > 0:
                def _ranks(x):
                    order = x.argsort()
                    ranks = np.empty_like(order, dtype=float)
                    ranks[order] = np.arange(len(x), dtype=float)
                    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
                    avg = np.bincount(inv, ranks) / cnt
                    return avg[inv]
                rx, ry = _ranks(a), _ranks(b)
                sx = (rx - rx.mean()) / (rx.std() + 1e-12)
                sy = (ry - ry.mean()) / (ry.std() + 1e-12)
                rho = float(np.mean(sx * sy))
            else:
                rho = float('nan')
            logger.info(f"[OwenMC][rnd {rnd}] Spearman(rank(value_prev), rank(value_now)) = {rho:.3f}")

        if LOG_THIS_ROUND:
            gm = {}
            for lid, plist in members_by_lid.items():
                if not plist:
                    continue
                gm[lid] = float(np.mean([getattr(p, "value", self.neutral_value) for p in plist]))
            logger.info(f"[OwenMC][rnd {rnd}] pre-regroup group-mean(values): {gm}")

        if do_regroup and (_skip_persist is not None or _was_resume_round) \
           and __import__("os").environ.get("SNOWFL_REGROUP_RESUME_GUARD", "1") == "1":
            print(f"[REGROUP-RESUME-GUARD][rnd {rnd}] skipping regroup on flagged round "
                  f"({_skip_persist or 'resume-transient (persist-guard off)'}) -> keeping previous tiering")
            do_regroup = False
        if do_regroup:
            self._regroup(server, default_val=neutral, cur_round=int(rnd))
            self._apply_regroup_to_strategy(strategy, proxies_all, rnd)
            if __import__("os").environ.get("SNOWFL_TIER_PROPS", "").strip() or (
                    __import__("os").environ.get("SNOWFL_TIER_ELIG", "0") == "1"
                    and __import__("os").environ.get("SNOWFL_DEVICE_CLASSES", "").strip()):
                try:
                    _cex = getattr(strategy, "clients_exit", {}) or {}
                    for _p in proxies_all:
                        if str(_p.cid) in _cex:
                            _p.lid = int(_cex[str(_p.cid)])
                    self._group_map = {p.cid: int(getattr(p, "lid", 0)) for p in proxies_all}
                    for _p in proxies_all:
                        _rec = self.mem.get(_p.cid, None)
                        if _rec is not None:
                            _rec["lid"] = int(_p.lid)
                    print(f"[TIER-PROPS][rnd {rnd}] groups re-synced to tiers: "
                          f"{sorted(__import__('collections').Counter(int(v) for v in _cex.values()).items())}")
                except Exception as _e_tp:
                    print(f"[TIER-PROPS][rnd {rnd}] group re-sync failed: {_e_tp}")

        proxies_all = self._collect_all_proxies(server)
        full_map = {p.cid: float(getattr(p, "value", neutral)) for p in proxies_all}

        self.last_values_map = dict(full_map)
        try:
            setattr(strategy, "_owen_values", dict(full_map))
            setattr(strategy, "_owen_round", int(rnd))
        except Exception:
            pass

        out_vals = [float(full_map.get(cid, neutral)) for cid in client_ids]

        if LOG_THIS_ROUND:
            try:
                import numpy as _np
                arr = _np.array(list(full_map.values()), dtype=float)
                logger.info(
                    f"[OwenMC][rnd {rnd}] fleet Owen stats: "
                    f"mean={arr.mean():.4f} std={arr.std():.4f} "
                    f"min={arr.min():.4f} p50={_np.median(arr):.4f} max={arr.max():.4f}"
                )
            except Exception:
                pass

        return {
            "Owen_MC": out_vals,
            "Owen_MC_full": full_map,
        }
