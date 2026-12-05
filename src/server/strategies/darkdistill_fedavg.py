from __future__ import annotations


import copy
import json
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flwr.common import (
    Parameters,
    Scalar,
    FitRes,
    parameters_to_weights,
    weights_to_parameters,
)
from flwr.server.client_proxy import ClientProxy

from src.server.strategies.scalefl_fedavg import ScaleFLFedAvg
from src.server.strategies.darkdistill_utils import (
    DifficultyGenerator,
    quantize_difficulty,
    rkd_loss,
    exit_pair_weight_mu,
    build_intermediate_model,
    ExitFeatureExtractor,
    infer_backbone,
)

logger = logging.getLogger(__name__)


def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class DarkDistillFedAvg(ScaleFLFedAvg):
    def __init__(self, *args, **kwargs):
        dd = kwargs.pop("darkdistill", None) or {}
        for _k in list(kwargs.keys()):
            if _k.startswith("darkdistill_"):
                dd[_k[len("darkdistill_") :]] = kwargs.pop(_k)

        for _k in (
            "runtime_owen_schedule",
            "owen_agg_warmup",
            "bn_bootstrap",
            "bn_sync_every",
            "bn_on_regroup",
            "bn_calib_source",
            "bn_calib_batches",
            "per_exit_floor_scale",
            "owen_clip_floor",
            "owen_clip_ceil",
            "owen_value_amplify",
        ):
            kwargs.pop(_k, None)

        super().__init__(*args, **kwargs)

        def _g(name, default):
            v = dd.get(name, default)
            return v

        self.dd_num_bins = int(_g("num_bins", 4))
        self.dd_d_h = int(_g("d_h", 1000))
        self.dd_d_eps = _g("d_eps", None)
        self.dd_gen_lr = float(_g("gen_lr", 1e-3))
        self.dd_kd_lr = float(_g("kd_lr", 1e-2))
        self.dd_kd_steps = int(_g("kd_steps", 5))
        self.dd_gen_steps = int(_g("gen_steps", 1))
        self.dd_gen_target = str(_g("gen_target", "post_stem_feat"))
        self.dd_backbone = _g("backbone", None)
        self.dd_use_angle = bool(_g("use_angle", True))
        self.dd_mu_negate = bool(_g("mu_negate", True))
        self.dd_huber_delta = float(_g("huber_delta", 1.0))
        self.dd_use_pl = bool(_g("use_pl", False))
        self.dd_local_scheme = str(_g("local_scheme", "none"))
        self.dd_gen_batch = int(_g("gen_batch", 64))
        self.dd_seed = int(_g("seed", 0))
        self.dd_device = str(
            _g("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dd_enabled = bool(_g("enabled", True))

        self.dd_num_classes = int(self._infer_num_classes())
        if self.dd_d_eps is None:
            self.dd_d_eps = self.dd_num_classes

        self.dd_backbone = infer_backbone(self)

        self._dd_generators: Dict[int, DifficultyGenerator] = {}
        self._dd_gen_opt: Dict[int, torch.optim.Optimizer] = {}
        self._dd_target_shape: Optional[Tuple[int, ...]] = None

        logger.info(
            "[DARKDISTILL] init: backbone=%s M=%d c=%d r=%d d_h=%d d_eps=%d gen_lr=%g kd_lr=%g "
            "kd_steps=%d gen_target=%s use_angle=%s mu_negate=%s local_scheme=%s use_pl=%s enabled=%s",
            self.dd_backbone,
            self.no_of_exits,
            self.dd_num_classes,
            self.dd_num_bins,
            self.dd_d_h,
            self.dd_d_eps,
            self.dd_gen_lr,
            self.dd_kd_lr,
            self.dd_kd_steps,
            self.dd_gen_target,
            self.dd_use_angle,
            self.dd_mu_negate,
            self.dd_local_scheme,
            self.dd_use_pl,
            self.dd_enabled,
        )

    def _infer_num_classes(self) -> int:
        try:
            return int(self.net_config.args["num_classes"])
        except Exception:
            pass
        try:
            return int(self.net_config.args["vocab_size"])
        except Exception:
            pass
        try:
            from src.utils import get_func_from_config

            arch_fn = get_func_from_config(self.net_config)
            probe = arch_fn(device="cpu", **copy.deepcopy(self.net_config.args))
            head0 = probe.exit_heads[0]
            fc = getattr(head0, "fc", head0)
            return int(fc.out_features)
        except Exception:
            return 10

    def _post_stem_shape(self) -> Tuple[int, ...]:
        from src.utils import get_func_from_config

        arch_fn = get_func_from_config(self.net_config)
        probe = arch_fn(device="cpu", **copy.deepcopy(self.net_config.args)).eval()
        hw = 32
        try:
            hw = int(getattr(self.ckp.config.data.args, "image_size", 32))
        except Exception:
            hw = 32
        with torch.no_grad():
            x = torch.zeros(1, 3, hw, hw)
            feat = F.relu(probe.bn1(probe.scaler(probe.conv1(x))))
            if not getattr(probe, "cifar", True) and hasattr(probe, "maxpool"):
                feat = probe.maxpool(feat)
        return tuple(int(s) for s in feat.shape[1:])

    def _vit_latent_shape(self) -> Tuple[int, ...]:
        from src.utils import get_func_from_config

        arch_fn = get_func_from_config(self.net_config)
        probe = arch_fn(device="cpu", **copy.deepcopy(self.net_config.args)).eval()
        embed_dim = int(getattr(probe, "embed_dim", getattr(probe, "num_features", 0)))
        n_patches = int(getattr(probe.patch_embed, "num_patches", 0))
        num_tokens = n_patches + 1
        return (num_tokens, embed_dim)

    def _gru_latent_shape(self) -> Tuple[int, ...]:
        from src.utils import get_func_from_config

        arch_fn = get_func_from_config(self.net_config)
        probe = arch_fn(device="cpu", **copy.deepcopy(self.net_config.args)).eval()
        embed_dim = int(getattr(probe, "embed_dim", 0))
        seq_len = 80
        for attr in ("seq_len", "sequence_length", "max_seq_len"):
            try:
                v = getattr(self.ckp.config.data.args, attr, None)
                if v is not None:
                    seq_len = int(v)
                    break
            except Exception:
                pass
        return (seq_len, embed_dim)

    def _gen_target_shape(self) -> Tuple[int, ...]:
        if self.dd_backbone == "vit" and not self.dd_target_shape_is_image():
            return self._vit_latent_shape()
        if self.dd_backbone == "gru" and not self.dd_target_shape_is_image():
            return self._gru_latent_shape()
        if self.dd_target_shape_is_image():
            hw = 32
            try:
                hw = int(getattr(self.ckp.config.data.args, "image_size", 32))
            except Exception:
                hw = 32
            return (3, hw, hw)
        return self._post_stem_shape()

    def dd_target_shape_is_image(self) -> bool:
        return self.dd_gen_target == "image"

    def _resume_state(self) -> dict:
        st = super()._resume_state()
        if self._dd_generators:
            st["_dd_target_shape"] = copy.deepcopy(self._dd_target_shape)
            st["_dd_generators"] = {m: {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}
                                    for m, g in self._dd_generators.items()}
            st["_dd_gen_opt"] = {m: o.state_dict() for m, o in self._dd_gen_opt.items()}
        return st

    def _restore_state(self, state: dict) -> None:
        gens = state.pop("_dd_generators", None)
        opts = state.pop("_dd_gen_opt", None) or {}
        shape = state.pop("_dd_target_shape", None)
        super()._restore_state(state)
        if not gens:
            return
        if shape is not None:
            self._dd_target_shape = shape
        self._build_generators()
        for m, sd in gens.items():
            if m in self._dd_generators:
                self._dd_generators[m].load_state_dict(sd)
        for m, sd in opts.items():
            if m in self._dd_gen_opt:
                self._dd_gen_opt[m].load_state_dict(sd)
        logger.info("[CHUNK-RESUME] DarkDistill: %d generators and their optimizers restored", len(gens))

    def _build_generators(self) -> None:
        if self._dd_generators:
            return
        if self._dd_target_shape is None:
            self._dd_target_shape = self._gen_target_shape()
        for m in range(1, self.no_of_exits):
            gen = DifficultyGenerator(
                num_classes=self.dd_num_classes,
                out_shape=self._dd_target_shape,
                d_eps=self.dd_d_eps,
                d_h=self.dd_d_h,
                output_activation=("tanh" if self.dd_target_shape_is_image() else None),
            ).to(self.dd_device)
            self._dd_generators[m] = gen
            self._dd_gen_opt[m] = torch.optim.Adam(gen.parameters(), lr=self.dd_gen_lr)
        logger.info(
            "[DARKDISTILL] built %d generators, target_shape=%s",
            len(self._dd_generators),
            self._dd_target_shape,
        )

    def _forward_from_target(
        self, model: nn.Module, x_tilde: torch.Tensor
    ) -> List[torch.Tensor]:
        if self.dd_target_shape_is_image():
            outs = model(x_tilde)
            return outs if isinstance(outs, (list, tuple)) else [outs]

        if self.dd_backbone == "vit":
            return self._forward_vit_from_latent(model, x_tilde)
        if self.dd_backbone == "gru":
            return self._forward_gru_from_latent(model, x_tilde)
        return self._forward_resnet_from_feat(model, x_tilde)

    def _forward_resnet_from_feat(
        self, model: nn.Module, x_tilde: torch.Tensor
    ) -> List[torch.Tensor]:
        if (not hasattr(model, "_heads_at_block")) or (
            getattr(model, "_heads_sig", None) != tuple(model.blks_to_exit)
        ):
            heads_at: Dict[int, List[int]] = {}
            for i, b in enumerate(model.blks_to_exit):
                heads_at.setdefault(int(b), []).append(i)
            model._heads_at_block = heads_at
            model._heads_sig = tuple(model.blks_to_exit)

        x = x_tilde

        import os as _os
        if (
            self.dd_backbone == "resnet"
            and _os.environ.get("SNOWFL_DD_RESNET_BOUND", "1") != "0"
            and x.dim() == 4
            and x.shape[1] >= 1
        ):
            C = int(x.shape[1])
            x = F.relu(F.group_norm(x, num_groups=C))
            if not getattr(self, "_dd_resnet_bound_logged", False):
                self._dd_resnet_bound_logged = True
                logger.info(
                    "[DARKDISTILL][resnet-bound] InstanceNorm+ReLU-bounding "
                    "generated ResNet post-stem latent before block injection "
                    "(off-manifold reverse-RKD fix); C=%d",
                    C,
                )

        outs: List[Optional[torch.Tensor]] = [None] * len(model.blks_to_exit)
        blk_idx = 0
        for stage in model.layers:
            for blk in stage:
                x = blk(x)
                idxs = model._heads_at_block.get(blk_idx)
                if idxs:
                    for i in idxs:
                        outs[i] = model.exit_heads[i](x)
                blk_idx += 1
        return [o for o in outs if o is not None]

    def _forward_vit_from_latent(
        self, model: nn.Module, x_tilde: torch.Tensor
    ) -> List[torch.Tensor]:
        D = int(getattr(model, "embed_dim", x_tilde.shape[-1]))
        x = x_tilde
        if x.shape[-1] != D:
            x = x[..., :D]

        if self.dd_backbone == "vit" and x.shape[-1] >= 1:
            x = F.layer_norm(x, (x.shape[-1],))
            if not getattr(self, "_dd_vit_bound_logged", False):
                self._dd_vit_bound_logged = True
                logger.info(
                    "[DARKDISTILL][vit-bound] LayerNorm-bounding generated ViT "
                    "latent before block injection (off-manifold RKD fix); D=%d",
                    int(x.shape[-1]),
                )

        x = model.pos_drop(x) if hasattr(model, "pos_drop") else x

        ee = list(
            getattr(model, "ee_layer_locations", getattr(model, "blks_to_exit", []))
        )
        depth_trunc = int(getattr(model, "depth_truncate", len(model.blocks)))
        blk_to_exits: Dict[int, List[int]] = {}
        for k, blk_idx in enumerate(ee):
            if blk_idx < depth_trunc:
                blk_to_exits.setdefault(int(blk_idx), []).append(k)

        outputs: List[Optional[torch.Tensor]] = [None] * len(ee)
        for i in range(depth_trunc):
            x = model.blocks[i](x)
            if i in blk_to_exits:
                for k in blk_to_exits[i]:
                    feat = model.exit_norms[k](x[:, 0])
                    outputs[k] = model.exit_heads[k](feat)
        return [o for o in outputs if o is not None]

    def _forward_gru_from_latent(
        self, model: nn.Module, x_tilde: torch.Tensor
    ) -> List[torch.Tensor]:
        x = x_tilde
        exit_layers = list(
            getattr(model, "_exit_layers", getattr(model, "blks_to_exit", []))
        )
        outs: List[torch.Tensor] = []
        h_prev = x
        head_ptr = 0
        n_layers = len(model.gru_layers)
        for li, gru in enumerate(model.gru_layers):
            y, _h = gru(h_prev)
            if li in exit_layers:
                logits = model.exit_heads[head_ptr](y)
                if isinstance(logits, torch.Tensor) and logits.dim() == 3:
                    logits = logits[:, -1, :]
                outs.append(logits)
                head_ptr += 1
            h_prev = y
        return outs

    def _sample_conditions_for_tier(
        self, m: int, p_d: np.ndarray, p_y: np.ndarray, n: int
    ):
        rng = np.random.default_rng(self.dd_seed + 1000 * m)
        r = self.dd_num_bins
        import math as _math

        upper = _math.log(self.dd_num_classes)
        edges = np.linspace(0.0, upper, r + 1)[:-1]
        pd = p_d.astype(np.float64)
        pd = pd / pd.sum() if pd.sum() > 0 else np.ones(r) / r
        py = p_y.astype(np.float64)
        py = (
            py / py.sum()
            if py.sum() > 0
            else np.ones(self.dd_num_classes) / self.dd_num_classes
        )
        d_bins = rng.choice(r, size=n, p=pd)
        d_val = edges[d_bins]
        y_int = rng.choice(self.dd_num_classes, size=n, p=py)
        return (
            torch.from_numpy(y_int).long(),
            torch.from_numpy(d_val).float(),
            torch.from_numpy(d_bins).long(),
        )

    def _tier_fedavg(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
        full_sd: Dict[str, np.ndarray],
    ) -> Tuple[
        Dict[int, Dict[str, np.ndarray]],
        Dict[int, float],
        Dict[int, np.ndarray],
        Dict[int, np.ndarray],
    ]:
        r = self.dd_num_bins
        c = self.dd_num_classes
        acc: Dict[int, Dict[str, np.ndarray]] = {}
        cnt: Dict[int, Dict[str, np.ndarray]] = {}
        cnt_raw: Dict[int, Dict[str, np.ndarray]] = {}
        tier_D: Dict[int, float] = {}
        pd_acc: Dict[int, np.ndarray] = {}
        py_acc: Dict[int, np.ndarray] = {}

        for client, fit_res in results:
            local_list = parameters_to_weights(fit_res.parameters)
            n = len(local_list)
            metrics = fit_res.metrics or {}
            lid_default = self.clients_exit.get(client.cid, 0)
            lid, local_keys, _reason = self._choose_keyset(
                n,
                lid_default,
                local_list,
                metrics.get("key_sig"),
                metrics.get("keyset_kind"),
            )
            w_i = float(getattr(fit_res, "num_examples", 1.0))

            if lid not in acc:
                acc[lid] = {
                    k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()
                }
                cnt[lid] = {
                    k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()
                }
                cnt_raw[lid] = {
                    k: np.zeros_like(v, dtype=np.float32) for k, v in full_sd.items()
                }
                tier_D[lid] = 0.0
                pd_acc[lid] = np.zeros(r, dtype=np.float64)
                py_acc[lid] = np.zeros(c, dtype=np.float64)

            tier_D[lid] += w_i

            _is_snip = (
                getattr(self, "_snip_any", False)
                and lid < len(self.pruning_mode)
                and str(self.pruning_mode[lid]).lower() == "snip"
                and lid in self._exit_index_map
                and float(
                    self.width_scaling[lid] if lid < len(self.width_scaling) else 1.0
                )
                < 0.999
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
                    ok = self._snip_scatter_add(
                        acc[lid], cnt[lid], cnt_raw[lid], full_sd, k, c_arr, w_i, snip_idxmap[k]
                    )
                    if ok:
                        continue
                min_shape = tuple(
                    min(gs, cs) for gs, cs in zip(g_arr.shape, c_arr.shape)
                )
                if any(mm == 0 for mm in min_shape):
                    continue
                region = tuple(slice(0, mm) for mm in min_shape)
                c_region = c_arr[region]
                if not np.all(np.isfinite(c_region)):
                    continue
                acc[lid][k][region] += w_i * c_region.astype(np.float32)
                cnt[lid][k][region] += w_i

            try:
                pkd = (
                    np.asarray(json.loads(metrics["pkd"]), dtype=np.float64)
                    if "pkd" in metrics
                    else None
                )
            except Exception:
                pkd = None
            try:
                pky = (
                    np.asarray(json.loads(metrics["pky"]), dtype=np.float64)
                    if "pky" in metrics
                    else None
                )
            except Exception:
                pky = None
            if pkd is not None and pkd.size == r:
                pd_acc[lid] += w_i * pkd
            if pky is not None and pky.size == c:
                py_acc[lid] += w_i * pky

        tier_sd: Dict[int, Dict[str, np.ndarray]] = {}
        tier_pd: Dict[int, np.ndarray] = {}
        tier_py: Dict[int, np.ndarray] = {}
        for lid in acc:
            sd_m = {}
            for k in self._all_full_keys:
                g_arr = full_sd[k]
                if not np.issubdtype(g_arr.dtype, np.floating):
                    sd_m[k] = g_arr.copy()
                    continue
                mask = cnt[lid][k] > 0
                avg = g_arr.astype(np.float32).copy()
                if np.any(mask):
                    avg[mask] = acc[lid][k][mask] / cnt[lid][k][mask]
                sd_m[k] = avg.astype(g_arr.dtype)
            tier_sd[lid + 1] = sd_m
            dm = pd_acc[lid]
            tier_pd[lid + 1] = (dm / dm.sum()) if dm.sum() > 0 else np.ones(r) / r
            ym = py_acc[lid]
            tier_py[lid + 1] = (ym / ym.sum()) if ym.sum() > 0 else np.ones(c) / c

        tier_D = {lid + 1: v for lid, v in tier_D.items()}
        return tier_sd, tier_D, tier_pd, tier_py

    def _train_generator(
        self, m: int, model_m: nn.Module, p_d: np.ndarray, p_y: np.ndarray
    ) -> float:
        gen = self._dd_generators[m]
        opt = self._dd_gen_opt[m]
        model_m = model_m.to(self.dd_device).eval()
        for p in model_m.parameters():
            p.requires_grad_(False)

        c = self.dd_num_classes
        last_loss = 0.0
        gen.train()
        for _ in range(max(1, self.dd_gen_steps)):
            y_int, d_val, d_bins = self._sample_conditions_for_tier(
                m, p_d, p_y, self.dd_gen_batch
            )
            y_int = y_int.to(self.dd_device)
            d_val = d_val.to(self.dd_device)
            x_tilde = gen.sample(y_int, d_val)

            outs = self._forward_from_target(model_m, x_tilde)
            if not outs:
                continue

            l_ce = 0.0
            for o in outs:
                l_ce = l_ce + F.cross_entropy(o, y_int)

            with torch.no_grad():
                ce1 = F.cross_entropy(
                    outs[0], y_int, reduction="none"
                )
                _idx, d_hat_lower, _hist = quantize_difficulty(
                    ce1, c=c, r=self.dd_num_bins
                )
                d_hat = torch.from_numpy(d_hat_lower).float().to(self.dd_device)
            l_dif = torch.abs(d_val - d_hat).mean()

            loss = l_dif + l_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())
        gen.eval()
        return last_loss

    def _reverse_kd(
        self,
        tier_models: Dict[int, nn.Module],
        tier_pd: Dict[int, np.ndarray],
        tier_py: Dict[int, np.ndarray],
        tier_D: Dict[int, float],
    ) -> None:
        device = self.dd_device
        present = sorted(tier_models.keys())
        if len(present) < 2:
            return

        M = self.no_of_exits
        denom = sum(v for mm, v in tier_D.items() if mm != M)
        denom = denom if denom > 0 else 1.0

        grads: Dict[
            int, Dict[str, torch.Tensor]
        ] = {}

        for m in present:
            if (m + 1) not in tier_models:
                continue
            teacher = tier_models[m].to(device).eval()
            student = tier_models[m + 1].to(device).train()
            for p in teacher.parameters():
                p.requires_grad_(False)
            for p in student.parameters():
                p.requires_grad_(True)

            gen = self._dd_generators.get(m)
            if gen is None:
                continue
            gen = gen.to(device).eval()

            n = self.dd_gen_batch
            y_int, d_val, d_bins = self._sample_conditions_for_tier(
                m,
                tier_pd[m],
                tier_py.get(m, np.ones(self.dd_num_classes) / self.dd_num_classes),
                n,
            )
            y_int = y_int.to(device)
            d_val = d_val.to(device)
            with torch.no_grad():
                x_tilde = gen.sample(y_int, d_val).detach()

            diff_T, F_T_list = self._per_exit_difficulty_and_feats(
                teacher, x_tilde, y_int
            )
            diff_S, F_S_list = self._per_exit_difficulty_and_feats(
                student, x_tilde, y_int, grad=True
            )

            mu = exit_pair_weight_mu(diff_T, diff_S, negate=self.dd_mu_negate).to(
                device
            )

            w_m = float(tier_D.get(m, 0.0)) / denom

            l_kd = 0.0
            for i in range(len(F_T_list)):
                for j in range(len(F_S_list)):
                    l_kd = l_kd + mu[i, j] * rkd_loss(
                        F_T_list[i].detach(),
                        F_S_list[j],
                        delta=self.dd_huber_delta,
                        use_angle=self.dd_use_angle,
                    )
            l_kd = w_m * l_kd

            student.zero_grad(set_to_none=True)
            g = torch.autograd.grad(
                l_kd,
                [p for p in student.parameters() if p.requires_grad],
                allow_unused=True,
                retain_graph=False,
            )
            param_names = [n for n, p in student.named_parameters() if p.requires_grad]
            grads[m + 1] = {
                pn: (gv.detach().clone() if gv is not None else None)
                for pn, gv in zip(param_names, g)
            }
            logger.info(
                "[DARKDISTILL][rkd] m=%d->%d  w_m=%.4f  L_KD=%.5f  mu_shape=%s",
                m,
                m + 1,
                w_m,
                float(l_kd.detach().cpu()),
                tuple(mu.shape),
            )

        for tier_s in sorted(grads.keys(), reverse=True):
            student = tier_models[tier_s]
            gmap = grads[tier_s]
            with torch.no_grad():
                for pn, p in student.named_parameters():
                    gv = gmap.get(pn)
                    if gv is not None and torch.isfinite(gv).all():
                        p.add_(gv, alpha=-self.dd_kd_lr)

    def _per_exit_difficulty_and_feats(self, model, x_tilde, y_int, grad: bool = False):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ExitFeatureExtractor(model) as ex:
            with ctx:
                outs = self._forward_from_target(model, x_tilde)
            feats = ex.features
        diff_per_exit = []
        feat_list = []
        for i in range(len(outs)):
            with torch.no_grad():
                ce_i = F.cross_entropy(outs[i], y_int, reduction="none")
                _idx, lower, _h = quantize_difficulty(
                    ce_i, c=self.dd_num_classes, r=self.dd_num_bins
                )
            diff_per_exit.append(lower)
            f = feats.get(i)
            if f is None:
                f = outs[i]
            feat_list.append(f if grad else f.detach())
        return diff_per_exit, feat_list

    def _exit_keys_for(self, exit_i: int) -> List[str]:
        if self.dd_backbone == "resnet":
            return list(self.exit_local_sd_keys.get(exit_i, []))
        import re as _re2
        _trunk_re = r"(?:blocks|gru_layers)\.(\d+)\."
        _be = [int(b) for b in (getattr(self, "blks_to_exit", []) or [])]
        _maxblk = -1
        for _k in self._all_full_keys:
            _m0 = _re2.match(_trunk_re, _k)
            if _m0:
                _maxblk = max(_maxblk, int(_m0.group(1)))
        _be = [(b if b >= 0 else _maxblk) for b in _be]
        _hi = _be[exit_i] if (0 <= exit_i < len(_be)) else _maxblk
        _lo = (_be[exit_i - 1] + 1) if (exit_i > 0 and (exit_i - 1) < len(_be)) else 0
        keys: List[str] = []
        head_prefix = f"exit_heads.{exit_i}."
        norm_prefix = f"exit_norms.{exit_i}."
        _exclusive = self.dd_backbone in ("vit", "gru")
        _nblk = 0
        for k in self._all_full_keys:
            if k.startswith("exit_heads."):
                if k.startswith(head_prefix):
                    keys.append(k)
            elif k.startswith("exit_norms."):
                if k.startswith(norm_prefix):
                    keys.append(k)
            elif _exclusive:
                _bm = _re2.match(_trunk_re, k)
                if _bm is not None:
                    if _lo <= int(_bm.group(1)) <= _hi:
                        keys.append(k); _nblk += 1
                elif exit_i == 0:
                    keys.append(k)
            else:
                keys.append(k)
        if _exclusive:
            _kind = "blocks" if self.dd_backbone == "vit" else "gru_layers"
            logger.info(f"[DARKDISTILL][exit_keys][{self.dd_backbone}][exit={exit_i}] owns "
                        f"{_kind} [{_lo},{_hi}] ({_nblk} trunk-keys, {len(keys)} total) "
                        f"- exclusive DepthFL ownership")
        return keys

    def _exit_wise_reassemble(
        self,
        tier_models: Dict[int, nn.Module],
        tier_D: Dict[int, float],
        full_sd: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        out_sd = {k: full_sd[k].astype(np.float32).copy() for k in self._all_full_keys}
        for exit_i in range(self.no_of_exits):
            contributing = [tm for tm in tier_models if tm >= exit_i + 1]
            if not contributing:
                continue
            keys_e = [k for k in self._exit_keys_for(exit_i) if k in out_sd]
            keyset = set(keys_e)
            total = sum(float(tier_D.get(tm, 0.0)) for tm in contributing)
            total = total if total > 0 else float(len(contributing))

            acc = {k: np.zeros_like(out_sd[k], dtype=np.float32) for k in keys_e}
            cnt = {k: np.zeros_like(out_sd[k], dtype=np.float32) for k in keys_e}

            for tm in contributing:
                w = float(tier_D.get(tm, 0.0))
                w = w if w > 0 else 1.0
                msd = tier_models[tm].state_dict()
                for k in keys_e:
                    if k not in msd:
                        continue
                    c_arr = _to_np(msd[k]).astype(np.float32)
                    g_arr = acc[k]
                    if c_arr.ndim != g_arr.ndim:
                        continue
                    min_shape = tuple(
                        min(gs, cs) for gs, cs in zip(g_arr.shape, c_arr.shape)
                    )
                    if any(mm == 0 for mm in min_shape):
                        continue
                    region = tuple(slice(0, mm) for mm in min_shape)
                    cr = c_arr[region]
                    if not np.all(np.isfinite(cr)):
                        continue
                    acc[k][region] += w * cr
                    cnt[k][region] += w

            for k in keys_e:
                mask = cnt[k] > 0
                if np.any(mask):
                    out_sd[k][mask] = acc[k][mask] / cnt[k][mask]

        return {k: out_sd[k].astype(full_sd[k].dtype) for k in self._all_full_keys}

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

        if not self.dd_enabled:
            return super().aggregate_fit(
                rnd, results, failures, current_parameters, server
            )

        full_params = self._ensure_full_global()
        full_list = parameters_to_weights(full_params)
        full_sd = {k: np.asarray(v) for k, v in zip(self._all_full_keys, full_list)}

        tier_sd, tier_D, tier_pd, tier_py = self._tier_fedavg(results, full_sd)
        if not tier_sd:
            logger.warning(
                "[DARKDISTILL][rnd %d] no usable tiers; falling back to ScaleFL", rnd
            )
            return super().aggregate_fit(
                rnd, results, failures, current_parameters, server
            )

        logger.info(
            "[DARKDISTILL][rnd %d] tiers=%s |D_m|=%s",
            rnd,
            sorted(tier_sd.keys()),
            {k: round(v, 1) for k, v in tier_D.items()},
        )

        tier_models: Dict[int, nn.Module] = {}
        for tm, sd in tier_sd.items():
            tier_models[tm] = build_intermediate_model(self, tm, sd)

        gen_losses = {}
        try:
            self._build_generators()
            for m in range(1, self.no_of_exits):
                if m not in tier_models:
                    continue
                gen_losses[m] = self._train_generator(
                    m, tier_models[m], tier_pd[m], tier_py.get(m)
                )
        except Exception as e:
            logger.warning(
                "[DARKDISTILL][rnd %d] generator training failed (%s); "
                "proceeding to exit-wise reassemble without KD",
                rnd,
                e,
            )

        try:
            for _ in range(max(1, self.dd_kd_steps)):
                self._reverse_kd(tier_models, tier_pd, tier_py, tier_D)
        except Exception as e:
            logger.warning(
                "[DARKDISTILL][rnd %d] reverse-KD failed (%s); "
                "exit-wise reassemble uses post-FedAvg tier models",
                rnd,
                e,
            )

        new_full_sd = self._exit_wise_reassemble(tier_models, tier_D, full_sd)
        new_full_list = [new_full_sd[k] for k in self._all_full_keys]
        new_params = weights_to_parameters(new_full_list)
        self._last_global_params = new_params

        metrics: Dict[str, Scalar] = {}
        train_summary: Dict[str, List[float]] = {}
        for _, fit_res in results:
            if not fit_res.metrics:
                continue
            for mk, mv in fit_res.metrics.items():
                try:
                    train_summary.setdefault(mk, []).append(float(mv))
                except (ValueError, TypeError):
                    pass
        for mk, vv in train_summary.items():
            if vv:
                metrics[f"mean_{mk}"] = float(np.mean(vv))
        for m, gl in gen_losses.items():
            metrics[f"dd_gen_loss_m{m}"] = float(gl)

        return new_params, metrics
