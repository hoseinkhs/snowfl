import copy
from typing import Any, Dict, Iterable, Optional

from src.apps.clients.scalefl_classification_client import ScaleFLClassificationClient
from src.apps.clients.reefl_classification_client import ReeFLClassificationClient
from src.models.model_utils import retarget_exit_preconv_bns
from src.models.model_utils import dump_trunk_taps, dump_ee_invariants, assert_ee_conv_bn_match
from src.models.snip_utils import recalibrate_bn


def _require_active_exit_keys_loaded(loaded_key_set, model_state_keys, lid, cid, context):
    model_keys = list(model_state_keys)
    required = sorted(k for k in model_keys if k.startswith(f"exit_heads.{int(lid)}."))
    if not required:
        return
    loaded_set = set(loaded_key_set)
    missing = [k for k in required if k not in loaded_set]
    if missing:
        nearby = sorted(k for k in model_keys if k.startswith("exit_heads."))[:8]
        raise RuntimeError(
            f"[client {cid}][lid {lid}] context={context}: "
            f"{len(missing)}/{len(required)} active-exit-head key(s) NOT loaded "
            f"from server wire. Silently retaining stale/random head weights "
            f"is disallowed.\n  missing examples: {missing[:6]}\n  "
            f"all exit_heads keys in model: {nearby}"
        )

def _prune_base_by_mask(base_cpu, snip_mask, **resnet_kwargs):
    if hasattr(base_cpu, "gru_layers"):
        import torch
        from src.models.gru_prune_utils import hard_prune_gru_layers
        _mask = snip_mask if isinstance(snip_mask, dict) else {}
        n = len(base_cpu.gru_layers)
        if not _mask or not any(_mask.get(f"gru_layers.{k}") for k in range(n)):
            return base_cpu
        keep = []
        for k in range(n):
            H = int(base_cpu.gru_layers[k].hidden_size)
            idx = _mask.get(f"gru_layers.{k}")
            keep.append(torch.arange(H, dtype=torch.long) if not idx
                        else torch.tensor(sorted(int(i) for i in idx), dtype=torch.long))
        return hard_prune_gru_layers(base_cpu, keep, adjust_exit_heads=True)
    from src.models.vit_prune_utils import model_is_vit_blocks
    if model_is_vit_blocks(base_cpu):
        from src.models.vit_prune_utils import hard_prune_vit
        _mask = snip_mask if isinstance(snip_mask, dict) else {}
        if not _mask:
            return base_cpu
        return hard_prune_vit(base_cpu, _mask)
    from src.models.snip_utils import hard_prune_resnet
    return hard_prune_resnet(base_cpu, snip_mask, **resnet_kwargs)


class SNOWFLClassificationClient(ScaleFLClassificationClient):
    def _exit_is_snip(self, exit_i: int) -> bool:
        try:
            pm = getattr(self.ckp.config.app, "args", None)
            modes = getattr(pm, "pruning_mode", []) if pm is not None else []
            return (exit_i < len(modes)) and (str(modes[exit_i]).lower() in ("snip", "synflow"))
        except Exception:
            return False

    def _mask_sig(self, d: dict) -> str:
        import json, hashlib
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def _net_matches_payload(self, order, parameters) -> bool:
        try:
            import numpy as _np
            sd = self.net.state_dict()
            _pmap = dict(zip(order, parameters))
            probes = [k for k in sd.keys()
                      if k.endswith("conv1.weight") or k.endswith("conv2.weight")]
            checked = 0
            for k in probes:
                if k in _pmap:
                    if tuple(sd[k].shape) != tuple(_np.asarray(_pmap[k]).shape):
                        return False
                    checked += 1
            return checked > 0
        except Exception:
            return False

    def _prepare_bn_for_recal(self, reset_running_stats: bool = False) -> None:
        import torch, torch.nn as nn

        static_bn = bool(getattr(self.ckp.config.app.args, "static_bn", True))
        if static_bn:
            print(f"[client {self.cid}] BN recal skipped (static_bn=True, ScaleFL mode)")
            return

        dev = next(self.net.parameters()).device
        for name, m in self.net.named_modules():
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
                if m.num_batches_tracked is None:
                    if hasattr(m, "num_batches_tracked"): delattr(m, "num_batches_tracked")
                    m.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long, device=dev))
                else:
                    m.num_batches_tracked = m.num_batches_tracked.to(dev, dtype=torch.long)

            if reset_running_stats:
                m.running_mean.zero_()
                m.running_var.fill_(1.0)
                if hasattr(m, "num_batches_tracked") and m.num_batches_tracked is not None:
                    m.num_batches_tracked.zero_()

    def _apply_mask_and_retarget(self, base_model, snip_mask, target_device):
        import gc
        base_cpu = copy.deepcopy(base_model).cpu()

        del base_model
        gc.collect()

        from src.models.snip_utils import hard_prune_resnet

        patch_batch = None
        patch_loader = self._build_loader_from_config("val")
        if patch_loader is not None:
            try:
                xb, _ = next(iter(patch_loader))
                patch_batch = xb[:256]
            except Exception:
                patch_batch = None

        if hasattr(base_cpu, "gru_layers"):
            pruned = _prune_base_by_mask(base_cpu, snip_mask)
            del base_cpu
            gc.collect()
            return pruned.to(target_device)

        if hasattr(base_cpu, "gru"):
            from src.models.gru_prune_utils import hard_prune_gru_uniform
            units = snip_mask.get("units", None)
            if units is None:
                result = base_cpu.to(target_device)
                return result
            pruned = hard_prune_gru_uniform(base_cpu, units)
            del base_cpu
            gc.collect()
            return pruned.to(target_device)

        from src.models.vit_prune_utils import model_is_vit_blocks
        if model_is_vit_blocks(base_cpu):
            from src.models.vit_prune_utils import hard_prune_vit
            pruned = hard_prune_vit(base_cpu, snip_mask)
            del base_cpu
            gc.collect()
            return pruned.to(target_device)

        pruned_cpu = hard_prune_resnet(
            base_cpu, snip_mask, patch_sample=patch_batch, patch_loader=patch_loader,
            patch_max_per_batch=64, width_scale=getattr(self, "width_scale", None)
        ).cpu()

        del base_cpu
        gc.collect()

        pruned = pruned_cpu.to(target_device, non_blocking=False)

        del pruned_cpu
        gc.collect()

        retarget_exit_preconv_bns(pruned, verbose=True)
        dump_trunk_taps(pruned, prefix=f"[client {self.cid}] ")
        dump_ee_invariants(pruned, prefix=f"[client {self.cid}] ")
        assert_ee_conv_bn_match(pruned, strict=False, prefix=f"[client {self.cid}] ")
        return pruned


    def _maybe_bn_recal(self, cfg):
        need_flag = bool(cfg.get("need_bn_recal", False)) or bool(getattr(self, "_need_bn_recal", False))
        print("need_flag", need_flag)
        if not need_flag:
            return
        try:
            loader, tag = self._pick_calibration_loader()
        except Exception as e:
            print(f"[client {self.cid}] BN recalibration skipped (no local calib loader: {e})")
            self._need_bn_recal = False
            return

        device = next(self.net.parameters()).device
        bn_batches = max(1, int(cfg.get("bn_calib_batches", 200)))
        try:
            n_avail = len(loader)
            if isinstance(n_avail, int) and n_avail > 0:
                bn_batches = min(bn_batches, n_avail)
        except Exception:
            pass

        first_after_surgery = bool(getattr(self, "_need_bn_recal", False))
        self._prepare_bn_for_recal(reset_running_stats=first_after_surgery)


        recalibrate_bn(
            self.net, loader, device=device,
            num_batches=bn_batches, max_per_batch=500,
            reset_running_stats=first_after_surgery,
            log_prefix=f"[client {self.cid}] "
        )
        print(f"[client {self.cid}] BN recalibration done ({tag}, batches={bn_batches}).")
        self._need_bn_recal = False

    def fit(self, parameters, config):
        try:
            return self._fit_inner(parameters, config)
        except Exception as e:
            import traceback, sys
            tb = traceback.format_exc()
            cid = getattr(self, "cid", "?")
            lid = getattr(self, "lid", "?")
            sys.stderr.write(
                f"\n!!! [DEBUG-FIT-FAIL] client={cid} lid={lid}\n"
                f"    {type(e).__name__}: {e}\n{tb}\n"
            )
            sys.stderr.flush()
            try:
                with open("/tmp/vit_client_failures.log", "a") as f:
                    f.write(f"\n=== client {cid} lid {lid} ===\n{type(e).__name__}: {e}\n{tb}\n")
            except Exception:
                pass
            raise

    def _fit_inner(self, parameters, config):
        import json, ast
        from hashlib import sha1
        from typing import Any, Dict, Iterable, Optional

        cfg: Dict[str, Any] = dict(config or {})

        lid_hint = cfg.get("lid_hint", None)

        print(f"[client {self.cid}] lid_hint check: lid_hint={lid_hint} (type={type(lid_hint).__name__}), self.lid={self.lid} (type={type(self.lid).__name__})")

        if lid_hint is not None and int(lid_hint) != self.lid:
            old_lid = self.lid
            new_lid = int(lid_hint)
            print(f"[client {self.cid}] EXIT REASSIGNMENT: lid {old_lid} -> {new_lid}. Rebuilding model.")

            self.lid = new_lid
            self._rebuild_model_for_new_lid(new_lid)

            self._last_mask_sig = None
            self._need_bn_recal = True

        raw = cfg.get("keys_prog", None)
        order: Optional[Iterable[str]] = None
        if isinstance(raw, (list, tuple)):
            order = list(raw)
        elif isinstance(raw, str):
            try:
                order = json.loads(raw)
            except Exception:
                try:
                    parsed = ast.literal_eval(raw)
                    if isinstance(parsed, (list, tuple)):
                        order = list(parsed)
                except Exception:
                    order = None

        if not order:
            order = list(self.local_sd_keys)
            print(f"[client {self.cid}] SNOWFL.fit(): keys_prog missing -> TRAINABLE payload ({len(order)} keys)")

        send_full = bool(cfg.get("send_full_local_state", False))
        self._payload_keys = (self.local_full_keys if send_full else order)

        snip_mask = cfg.get("snip_mask", None)
        if isinstance(snip_mask, str):
            try:
                snip_mask = json.loads(snip_mask)
            except Exception:
                snip_mask = None

        have_mask = isinstance(snip_mask, dict) and len(snip_mask) > 0
        _snip_dense = cfg.get("snip_dense", None)
        if have_mask:
            sig = self._mask_sig(snip_mask)
            if sig != getattr(self, "_last_mask_sig", None):
                dev = next(self.net.parameters()).device
                _already_narrow = bool(_snip_dense) and self._net_matches_payload(order, parameters)
                if _already_narrow:
                    print(f"[client {self.cid}][build-once] self.net already narrow "
                          f"(lid={getattr(self, 'lid', '?')}); SKIP per-round SNIP resurgery "
                          f"(scale-structural net + direct load).")
                elif _snip_dense:
                    try:
                        import gc
                        from src.models.snip_utils import hard_prune_resnet
                        from src.models.model_utils import retarget_exit_preconv_bns
                        print(f"[client {self.cid}]Mask changed (sig={sig}). "
                              f"Rebuild with FC fix (no BN recal).")
                        _old = self.net
                        del _old
                        gc.collect()
                        if str(dev).startswith("cuda"):
                            import torch
                            torch.cuda.empty_cache()
                        base_cpu = copy.deepcopy(self._fullwidth_template).cpu()
                        pruned_cpu = _prune_base_by_mask(
                            base_cpu, snip_mask,
                            patch_sample=None, patch_loader=None,
                            skip_deepcopy=True,
                            width_scale=getattr(self, "width_scale", None),
                        ).cpu()
                        del base_cpu
                        gc.collect()
                        self.net = pruned_cpu.to(dev, non_blocking=False)
                        del pruned_cpu
                        gc.collect()
                        if not hasattr(self.net, "gru_layers"):
                            retarget_exit_preconv_bns(self.net, verbose=True)
                    except Exception as _v98c_err:
                        print(f"[client {self.cid}]ERROR in lightweight rebuild: "
                              f"{_v98c_err}. Falling back to full rebuild.")
                        import traceback; traceback.print_exc()
                        base = copy.deepcopy(self._fullwidth_template).cpu()
                        self.net = self._apply_mask_and_retarget(base, snip_mask, dev)
                else:
                    print(f"[client {self.cid}] Received new SNIP mask (sig={sig}). "
                          f"Rebuilding from full-width template.")
                    base = copy.deepcopy(self._fullwidth_template).cpu()
                    self.net = self._apply_mask_and_retarget(base, snip_mask, dev)
                self._last_mask_sig = sig
                self._refresh_keylists_after_surgery()
                self._apply_trainability_after_surgery()
                if not _already_narrow:
                    self._need_bn_recal = True
            else:
                print(f"[client {self.cid}] SNIP mask unchanged (sig={sig}); skipping re-prune).")

            try:
                if have_mask and not hasattr(self.net, "gru_layers"):
                    import numpy as _npca
                    _sdca = self.net.state_dict()
                    _pmapca = dict(zip(order, parameters))
                    _decision = "SKIP(uniform-kept)" if (
                        bool(_snip_dense) and self._net_matches_payload(order, parameters)
                    ) else "REBUILD(from-mask)"
                    _mods = dict(self.net.named_modules())
                    _trunk_convs = [
                        n for n, m in _mods.items()
                        if hasattr(m, "out_channels") and (n.endswith("conv1") or n.endswith("conv2"))
                        and not n.startswith("exit_heads.")
                    ]
                    _n_mis = 0
                    _mis_ex = []
                    for _cn in sorted(_trunk_convs):
                        _wk = _cn + ".weight"
                        _net_keep = int(getattr(_mods[_cn], "out_channels", -1))
                        _msk = snip_mask.get(_cn) if isinstance(snip_mask, dict) else None
                        _mask_keep = (len(_msk) if _msk else -1)
                        _pay = _pmapca.get(_wk)
                        _pay_out = (int(_npca.asarray(_pay).shape[0]) if _pay is not None else -1)
                        _net_vs_mask = (_mask_keep < 0) or (_net_keep == _mask_keep)
                        _net_vs_pay = (_pay_out < 0) or (_net_keep == _pay_out)
                        if not (_net_vs_mask and _net_vs_pay):
                            _n_mis += 1
                            if len(_mis_ex) < 8:
                                _mis_ex.append(
                                    f"{_cn}: mask_keep={_mask_keep} net_keep={_net_keep} payload_out={_pay_out}"
                                )
                    print(f"[CLIENT-APPLY][client {self.cid}] lid={self.lid} "
                          f"width_scale={float(getattr(self,'width_scale',1.0)):.3f} "
                          f"decision={_decision} trunk_convs={len(_trunk_convs)} "
                          f"geom_mismatches={_n_mis} "
                          f"(net_keep vs mask_keep vs payload_out; >0 => client built WRONG channels)")
                    if _n_mis > 0:
                        print(f"[CLIENT-APPLY][client {self.cid}][MISMATCH] {_mis_ex}")
            except Exception as _cape:
                print(f"[CLIENT-APPLY][client {self.cid}] trace failed: {_cape}")

        if have_mask and _snip_dense:
            import torch
            import numpy as np
            _my_sd = self.net.state_dict()
            _loaded = 0
            _prefix_sliced = 0
            _mismatch = 0
            _mismatch_examples = []
            for k, w in zip(order, parameters):
                if k not in _my_sd:
                    continue
                t = torch.from_numpy(np.asarray(w))
                if t.dtype != _my_sd[k].dtype:
                    t = t.to(_my_sd[k].dtype)
                if t.shape == _my_sd[k].shape:
                    _my_sd[k].copy_(t.to(_my_sd[k].device))
                    _loaded += 1
                else:
                    if not (k.startswith("exit_heads.") or ".fc." in k):
                        raise RuntimeError(
                            f"[SNIP][D2] client load: TRUNK key '{k}' shape {tuple(t.shape)} != net "
                            f"{tuple(_my_sd[k].shape)} -> net geometry != payload (build-once probe "
                            f"missed a non-uniform stage). Refusing to prefix-slice WRONG channels.")
                    _sl = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, _my_sd[k].shape))
                    _my_sd[k][_sl].copy_(t[_sl].to(_my_sd[k].device))
                    _prefix_sliced += 1
                    if len(_mismatch_examples) < 5:
                        _mismatch_examples.append((k, list(t.shape), list(_my_sd[k].shape)))
            self.net.load_state_dict(_my_sd, strict=False)
            print(f"[client {self.cid}]SNIP direct load: "
                  f"{_loaded}/{len(_my_sd)} exact + {_prefix_sliced} head-prefix-sliced, "
                  f"{_mismatch} unloaded")
            try:
                _sd2 = self.net.state_dict()
                _c1w = _sd2.get("conv1.weight")
                _fck = f"exit_heads.{self.lid}.fc.weight"
                _fcw = _sd2.get(_fck)
                _f0k = f"exit_heads.{self.lid}.features.0.weight"
                _f0w = _sd2.get(_f0k)
                print(f"[client {self.cid}][HEAD-TRACE] lid={self.lid} "
                      f"conv1_out={(tuple(_c1w.shape)[0] if _c1w is not None else '?')} "
                      f"head_in={(tuple(_f0w.shape)[1] if _f0w is not None else '?')} "
                      f"{_fck}_norm={(float(_fcw.norm()) if _fcw is not None else -1.0):.4f} "
                      f"fc_shape={(tuple(_fcw.shape) if _fcw is not None else '?')}")
            except Exception as _te:
                print(f"[client {self.cid}][HEAD-TRACE] failed: {_te}")
            _hpref_c = f"exit_heads.{self.lid}."
            _head_total_c = sum(1 for k in _my_sd if k.startswith(_hpref_c))
            _head_loaded_c = 0
            for _hk, _hw in zip(order, parameters):
                if _hk.startswith(_hpref_c) and _hk in _my_sd:
                    import numpy as _npc
                    if tuple(_npc.asarray(_hw).shape) == tuple(_my_sd[_hk].shape):
                        _head_loaded_c += 1
            print(f"[SNIP-HEAD][client {self.cid}] lid={self.lid} "
                  f"head_keys_loaded={_head_loaded_c}/{_head_total_c} "
                  f"(< total => head/FC RANDOM-init this round => collapse)")
            if _mismatch > 0:
                print(f"[client {self.cid}]Mismatch examples: {_mismatch_examples}")
            if 'conv1.weight' in _my_sd:
                _c1 = _my_sd['conv1.weight']
                print(f"[LOAD-DIAG][client {self.cid}][AFTER_LOAD] conv1.weight: "
                      f"shape={list(_c1.shape)}, abs_mean={_c1.abs().mean():.6f}")
        elif have_mask:
            try:
                import gc as _gc
                import torch
                import numpy as np
                from src.models.snip_utils import hard_prune_resnet as _hp
                print(f"[client {self.cid}][fallback] Full-width load + hard_prune: "
                      f"order={len(order)} keys, mask_keys={len(snip_mask)}")
                _base = copy.deepcopy(self._fullwidth_template).cpu()
                _base_sd = _base.state_dict()
                _load_count = 0
                _loaded_keys_376 = set()
                for k, w in zip(order, parameters):
                    if k in _base_sd:
                        t = torch.from_numpy(np.asarray(w))
                        ref = _base_sd[k]
                        if t.dtype != ref.dtype:
                            t = t.to(ref.dtype)
                        if t.shape == ref.shape:
                            _base_sd[k] = t
                            _load_count += 1
                            _loaded_keys_376.add(k)
                        else:
                            slices = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, ref.shape))
                            _base_sd[k][slices] = t[slices]
                            _load_count += 1
                            _loaded_keys_376.add(k)
                _require_active_exit_keys_loaded(
                    _loaded_keys_376, _base_sd.keys(),
                    self.lid, self.cid, context="load-fallback",
                )
                _base.load_state_dict(_base_sd, strict=False)
                _patch_batch = None
                _patch_loader = self._build_loader_from_config("val")
                if _patch_loader is not None:
                    try:
                        _xb, _ = next(iter(_patch_loader))
                        _patch_batch = _xb[:64]
                    except Exception:
                        pass
                if _patch_batch is None:
                    _patch_loader2 = self._build_loader_from_config("train")
                    if _patch_loader2 is not None:
                        try:
                            _xb, _ = next(iter(_patch_loader2))
                            _patch_batch = _xb[:64]
                        except Exception:
                            pass
                _pruned = _prune_base_by_mask(_base, snip_mask,
                              patch_sample=_patch_batch,
                              patch_loader=_patch_loader,
                              patch_max_per_batch=64)
                _dev = next(self.net.parameters()).device
                self.net = _pruned.to(_dev)
                self._refresh_keylists_after_surgery()
                self._apply_trainability_after_surgery()
                del _base, _base_sd
                _gc.collect()
                print(f"[client {self.cid}][fallback] hard_prune done: "
                      f"{len(self.net.state_dict())} keys")
            except Exception as _e:
                print(f"[client {self.cid}][fallback] ERROR: {_e}")
                self.set_parameters(parameters, keys_override=order)
        else:
            self.set_parameters(parameters, keys_override=order)

        sd = self.net.state_dict()
        reloaded_arrays = []
        for k in order:
            if k in sd:
                reloaded_arrays.append(sd[k].detach().cpu().numpy())
            else:
                import numpy as _np
                reloaded_arrays.append(_np.zeros(1, dtype=_np.float32))

        if _snip_dense:
            if self._need_bn_recal:
                print(f"[client {self.cid}]Skipping BN recal - server sent correct BN stats via direct load.")
                self._need_bn_recal = False
        if self._need_bn_recal:
            if hasattr(self.net, "gru_layers"):
                print(f"[client {self.cid}][GRU-FIX] BN recal SKIPPED (no BN in GRU model)")
                self._need_bn_recal = False
            try:
                src = str(cfg.get("bn_calib_source", "val")).lower()
                if src in ("val", "server_val"):
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")
                elif src == "train":
                    loader = self._build_loader_from_config("train") or self._build_loader_from_config("val")
                else:
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")

                if loader is not None and self._need_bn_recal:
                    device = next(self.net.parameters()).device
                    bn_batches = max(1, int(cfg.get("bn_calib_batches", 200)))
                    try:
                        n_avail = len(loader)
                        if isinstance(n_avail, int) and n_avail > 0:
                            bn_batches = min(bn_batches, n_avail)
                    except Exception:
                        pass
                    self._prepare_bn_for_recal(reset_running_stats=True)
                    recalibrate_bn(
                        self.net, loader, device=device,
                        num_batches=bn_batches, max_per_batch=500,
                        reset_running_stats=True,
                        log_prefix=f"[client {self.cid}] "
                    )
                    print(f"[client {self.cid}] BN recalibration done after SNIP surgery (batches={bn_batches}).")
                else:
                    print(f"[client {self.cid}] BN recalibration skipped (no calibration loader).")
            except Exception as e:
                print(f"[client {self.cid}] BN recalibration skipped ({e}).")
            finally:
                self._need_bn_recal = False

        prev_depth = getattr(self, "depth_training", False)
        self.depth_training = True

        import torch as _t89
        _diag_before = {}
        try:
            _sd_pre = self.net.state_dict()
            for _dk in ["conv1.weight", "bn1.weight", "bn1.bias",
                        "exit_heads.0.fc.weight" if self.lid == 0 else f"exit_heads.{self.lid}.fc.weight"]:
                if _dk in _sd_pre:
                    _v = _sd_pre[_dk].detach().float()
                    _diag_before[_dk] = _v.clone()
                    print(f"[DIAG1][client {self.cid}][BEFORE_TRAIN] {_dk}: "
                          f"shape={list(_v.shape)} abs_mean={_v.abs().mean():.6f} "
                          f"std={_v.std():.6f} min={_v.min():.6f} max={_v.max():.6f}")
            for _nm, _mod in self.net.named_modules():
                if isinstance(_mod, _t89.nn.modules.batchnorm._BatchNorm) and _nm == "bn1":
                    _has_rm = getattr(_mod, "running_mean", None) is not None
                    _has_rv = getattr(_mod, "running_var", None) is not None
                    print(f"[DIAG1][client {self.cid}][BEFORE_TRAIN] BN '{_nm}': "
                          f"track={_mod.track_running_stats} has_running_mean={_has_rm} "
                          f"has_running_var={_has_rv} "
                          f"weight_mean={_mod.weight.abs().mean():.4f} "
                          f"nf={_mod.num_features}")
                    if _has_rm:
                        print(f"[DIAG1][client {self.cid}][BEFORE_TRAIN] BN '{_nm}' running_mean: "
                              f"abs_mean={_mod.running_mean.abs().mean():.6f} "
                              f"running_var_mean={_mod.running_var.mean():.6f}")
                    break
            self.net.eval()
            _test_loader = self._build_loader_from_config("val")
            if _test_loader is not None:
                _correct = 0; _total = 0
                with _t89.no_grad():
                    for _xb, _yb in _test_loader:
                        _xb = _xb.to(next(self.net.parameters()).device)
                        _yb = _yb.to(_xb.device)
                        _out = self.net(_xb)
                        if isinstance(_out, (tuple, list)):
                            if len(_out) > self.lid:
                                _out = _out[self.lid]
                            else:
                                _out = _out[-1]
                        if isinstance(_out, dict):
                            _out = _out.get(self.lid, list(_out.values())[-1])
                        _pred = _out.argmax(dim=1)
                        _correct += (_pred == _yb).sum().item()
                        _total += _yb.size(0)
                        if _total >= 500:
                            break
                _pre_acc = 100.0 * _correct / max(_total, 1)
                print(f"[DIAG1][client {self.cid}][BEFORE_TRAIN] pre_train_acc={_pre_acc:.2f}% "
                      f"({_correct}/{_total})")
        except Exception as _e89:
            print(f"[DIAG1][client {self.cid}][BEFORE_TRAIN] diag error: {_e89}")

        try:
            self.net.train()
            result = ReeFLClassificationClient.fit(self, reloaded_arrays, cfg)
        finally:
            self.depth_training = prev_depth

        try:
            _sd_post = self.net.state_dict()
            for _dk in _diag_before:
                if _dk in _sd_post:
                    _v = _sd_post[_dk].detach().float()
                    _delta = (_v - _diag_before[_dk]).abs().mean().item()
                    print(f"[DIAG2][client {self.cid}][AFTER_TRAIN] {_dk}: "
                          f"abs_mean={_v.abs().mean():.6f} std={_v.std():.6f} "
                          f"DELTA_abs_mean={_delta:.6f}")
            if isinstance(result, tuple) and len(result) >= 3 and isinstance(result[2], dict):
                _tloss = result[2].get("fed_train_loss", "?")
                print(f"[DIAG2][client {self.cid}][AFTER_TRAIN] train_loss={_tloss} "
                      f"lid={self.lid} payload_keys={len(self._payload_keys)}")
        except Exception as _e89b:
            print(f"[DIAG2][client {self.cid}][AFTER_TRAIN] diag error: {_e89b}")

        if isinstance(result, tuple) and len(result) == 3 and isinstance(result[2], dict):
            sd = self.net.state_dict()
            payload = [sd[k].detach().cpu().numpy() for k in self._payload_keys if k in sd]
            ks = self._payload_keys
            _missing = [k for k in self._payload_keys if k not in sd]
            if _missing:
                import sys as _sys
                _sys.stderr.write(
                    f"\n!!! [PAYLOAD-FILTER-DROP] cid={self.cid} lid={self.lid} "
                    f"len(payload_keys)={len(self._payload_keys)} sent_payload={len(payload)} "
                    f"dropped={len(_missing)} missing_keys={_missing[:6]} "
                    f"sd_has_gru3={'gru_layers.3.weight_ih_l0' in sd}\n")
                _sys.stderr.flush()

            if self._exit_is_snip(self.lid):
                import numpy as _np96
                for _i96, _k96 in enumerate(ks):
                    if _k96 == 'conv1.weight' and _i96 < len(payload):
                        _w96 = payload[_i96]
                        print(f"[SEND-DIAG][client {self.cid}][SEND_BACK] {_k96}: "
                              f"shape={list(_w96.shape)}, abs_mean={abs(_w96).mean():.6f}, "
                              f"sum={_w96.sum():.6f}, [0,0,0,0]={_w96[0,0,0,0]:.6f}")
                        break

            try:
                if self._exit_is_snip(self.lid) and not hasattr(self.net, "gru_layers"):
                    import numpy as _npd
                    _kw = dict(zip(ks, payload))
                    _trunk_ret = {
                        _k: int(_npd.asarray(_kw[_k]).shape[0])
                        for _k in ks
                        if _k in _kw and (_k.endswith("conv1.weight") or _k.endswith("conv2.weight"))
                        and not _k.startswith("exit_heads.")
                    }
                    _items = list(_trunk_ret.items())
                    print(f"[CLIENT-APPLY][DELTA][client {self.cid}] lid={self.lid} "
                          f"returned_trunk_convs={len(_trunk_ret)} "
                          f"out_ch(first8)={_items[:8]}")
            except Exception as _de:
                print(f"[CLIENT-APPLY][DELTA][client {self.cid}] trace failed: {_de}")

            key_sig = sha1("|".join(ks).encode()).hexdigest()[:10]
            key_kind = "full" if set(ks) == set(self.local_full_keys) else "train"
            width = float(getattr(self, "width_scale", 1.0))
            result[2].setdefault("width_scale", width)
            result[2].setdefault("key_sig", key_sig)
            result[2].setdefault("keyset_kind", key_kind)
            result = (payload, result[1], result[2])

        return result

    def _rebuild_model_for_new_lid(self, new_lid: int):
        import copy
        from src.utils import get_func_from_config

        arch_fn = get_func_from_config(self.net_config)
        net_args = copy.deepcopy(self.net_config.args)

        _ref_args = copy.deepcopy(self.net_config.args)
        _ref_args.pop("depth", None)
        _ref_args.pop("blks_to_exit", None)
        _ref_args["width_scale"] = 1.0
        _ref_net = arch_fn(device="cpu", **_ref_args)
        resolved_locs = [int(b) for b in _ref_net.blks_to_exit]
        del _ref_net

        width_scale = 1.0
        try:
            ws_list = getattr(self.ckp.config.app.args, 'width_scaling', None)
            print(f"[client {self.cid}][rebuild] ws_list={ws_list}, new_lid={new_lid}")
            if ws_list is not None and new_lid < len(ws_list):
                width_scale = float(ws_list[new_lid])
                print(f"[client {self.cid}][rebuild] Using width_scale={width_scale} from config")
            else:
                print(f"[client {self.cid}][rebuild] WARNING: Using default width_scale=1.0 (ws_list={ws_list}, new_lid={new_lid})")
        except Exception as e:
            print(f"[client {self.cid}][rebuild] Exception getting width_scale: {e}")

        blk_to_exit = resolved_locs[new_lid] if new_lid < len(resolved_locs) else resolved_locs[-1]
        net_args['depth'] = blk_to_exit + 1
        net_args['blks_to_exit'] = resolved_locs[:new_lid + 1]
        net_args['no_of_exits'] = new_lid + 1
        net_args['ee_layer_locations'] = resolved_locs[:new_lid + 1]
        if hasattr(self.net, "gru_layers"):
            net_args['ee_zero_based'] = True
        net_args['width_scale'] = width_scale

        device = next(self.net.parameters()).device
        self.net = arch_fn(device=device, **net_args)

        if hasattr(self.net, "exit_heads"):
            _nh = len(self.net.exit_heads)
            if _nh != new_lid + 1:
                raise RuntimeError(
                    f"[client {self.cid}][rebuild] exit_heads mismatch: built {_nh} heads "
                    f"for lid={new_lid} (expected {new_lid + 1}). "
                    f"ee_layer_locations={net_args.get('ee_layer_locations')} "
                    f"blks_to_exit={net_args.get('blks_to_exit')} depth={net_args.get('depth')} "
                    f"-> the rebuilt model's keyset would desync from the server's "
                    f"exit_local_sd_keys[{new_lid}]. Refusing to train a mis-built model.")

        self.width_scale = width_scale

        template_args = copy.deepcopy(net_args)
        template_args['width_scale'] = 1.0
        self._fullwidth_template = arch_fn(device='cpu', **template_args)

        self._head_prefix = f"exit_heads.{new_lid}."

        self.local_full_keys = []
        self.local_sd_keys = []
        self.head_only_keys = []

        self._refresh_keylists_after_surgery()
        self._apply_trainability_after_surgery()

        print(f"[client {self.cid}] Rebuilt model for lid={new_lid}: depth={blk_to_exit + 1}, exits={new_lid + 1}, width={width_scale}")


    def _fit(self, parameters, config):
        cfg: Dict[str, Any] = dict(config or {})

        try:
            order: Optional[Iterable[str]] = list(cfg.get("keys_prog", []))
        except Exception:
            order = None

        send_full = bool(cfg.get("send_full_local_state", False))
        self._payload_keys = (self.local_full_keys if send_full else (order or self.local_sd_keys))

        snip_mask = cfg.get("snip_mask", None)
        if isinstance(snip_mask, str):
            try:
                import json
                snip_mask = json.loads(snip_mask)
            except Exception:
                snip_mask = None

        have_mask = isinstance(snip_mask, dict) and len(snip_mask) > 0
        if have_mask:
            sig = self._mask_sig(snip_mask)
            if sig != getattr(self, "_last_mask_sig", None):
                print(f"[client {self.cid}] Received new SNIP mask (sig={sig}). Rebuilding from full-width template.")
                dev = next(self.net.parameters()).device

                old_net = self.net
                del old_net
                import gc
                gc.collect()
                if str(dev).startswith("cuda"):
                    import torch
                    torch.cuda.empty_cache()

                base = copy.deepcopy(self._fullwidth_template).cpu()
                self.net = self._apply_mask_and_retarget(base, snip_mask, dev)
                self._last_mask_sig = sig

                self._refresh_keylists_after_surgery()
                self._apply_trainability_after_surgery()

                self._need_bn_recal = True
            else:
                print(f"[client {self.cid}] SNIP mask unchanged (sig={sig}); skipping re-prune).")

        if have_mask:
            try:
                import gc as _gc
                import traceback as _tb
                import torch
                import numpy as np
                from src.models.snip_utils import hard_prune_resnet as _hp
                _base = copy.deepcopy(self._fullwidth_template).cpu()
                _base_sd = _base.state_dict()
                _order = order or self.local_sd_keys
                _loaded_keys_733 = set()
                for k, w in zip(_order, parameters):
                    if k in _base_sd:
                        t = torch.from_numpy(np.asarray(w))
                        ref = _base_sd[k]
                        if t.dtype != ref.dtype:
                            t = t.to(ref.dtype)
                        if t.shape == ref.shape:
                            _base_sd[k] = t
                            _loaded_keys_733.add(k)
                        else:
                            slices = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, ref.shape))
                            _base_sd[k][slices] = t[slices]
                            _loaded_keys_733.add(k)
                _require_active_exit_keys_loaded(
                    _loaded_keys_733, _base_sd.keys(),
                    self.lid, self.cid, context="fit-fallback",
                )
                _base.load_state_dict(_base_sd, strict=False)
                _patch_batch = None
                _pl = self._build_loader_from_config("val") or self._build_loader_from_config("train")
                if _pl is not None:
                    try:
                        _xb, _ = next(iter(_pl))
                        _patch_batch = _xb[:64]
                    except Exception:
                        pass
                _pruned = _prune_base_by_mask(_base, snip_mask,
                              patch_sample=_patch_batch, patch_loader=_pl, patch_max_per_batch=64)
                _pruned_sd = _pruned.state_dict()
                _my_sd = self.net.state_dict()
                _loaded = 0
                for k in _my_sd:
                    if k in _pruned_sd and _my_sd[k].shape == _pruned_sd[k].shape:
                        _my_sd[k].copy_(_pruned_sd[k].to(_my_sd[k].device))
                        _loaded += 1
                self.net.load_state_dict(_my_sd, strict=False)
                del _base, _pruned, _pruned_sd, _base_sd
                _gc.collect()
                print(f"[client {self.cid}]_fit SNIP-aware loading: {_loaded}/{len(_my_sd)} keys")
            except Exception as _e:
                import traceback as _tb
                print(f"[client {self.cid}]_fit ERROR: {_e}\n{_tb.format_exc()}")
                self.set_parameters(parameters, keys_override=order or self.local_sd_keys)
        else:
            self.set_parameters(parameters, keys_override=order or self.local_sd_keys)
        print("self._need_bn_recal", self._need_bn_recal)
        if self._need_bn_recal:
            try:
                src = str(cfg.get("bn_calib_source", "val")).lower()
                if src in ("val", "server_val"):
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")
                elif src == "train":
                    loader = self._build_loader_from_config("train") or self._build_loader_from_config("val")
                else:
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")

                if loader is not None:
                    device = next(self.net.parameters()).device
                    bn_batches = max(1, int(cfg.get("bn_calib_batches", 400)))
                    try:
                        n_avail = len(loader)
                        if isinstance(n_avail, int) and n_avail > 0:
                            bn_batches = min(bn_batches, n_avail)
                    except Exception:
                        pass
                    first_after_surgery = bool(getattr(self, "_need_bn_recal", False))
                    first_after_surgery = True
                    self._prepare_bn_for_recal(reset_running_stats=first_after_surgery)
                    recalibrate_bn(
                        self.net,
                        loader,
                        device=device,
                        num_batches=bn_batches,
                        max_per_batch=500,
                        reset_running_stats=first_after_surgery,
                        log_prefix=f"[client {self.cid}] "
                    )
                    if first_after_surgery:
                        self._need_bn_recal = False

                    print(f"[client {self.cid}] BN recalibration done (src={src}, batches={bn_batches}).")
                else:
                    print(f"[client {self.cid}] BN recalibration skipped (no calibration loader).")
            except Exception as e:
                print(f"[client {self.cid}] BN recalibration skipped ({e}).")
            finally:
                self._need_bn_recal = False
        prev_depth = getattr(self, "depth_training", False)
        self.depth_training = True
        try:
            self.net.train()
            result = ReeFLClassificationClient.fit(self, parameters, cfg)
        finally:
            self.depth_training = prev_depth

        try:
            from hashlib import sha1
            ks = getattr(self, "_payload_keys", self.local_sd_keys)
            key_sig = sha1("|".join(ks).encode()).hexdigest()[:10]
            key_kind = "full" if set(ks) == set(self.local_full_keys) else "train"
            width = float(getattr(self, "width_scale", 1.0))

            if hasattr(result, "metrics") and isinstance(result, dict):
                result.setdefault("width_scale", width)
                result.setdefault("key_sig", key_sig)
                result.setdefault("keyset_kind", key_kind)
            elif isinstance(result, tuple) and len(result) == 3 and isinstance(result[2], dict):
                result[2].setdefault("width_scale", width)
                result[2].setdefault("key_sig", key_sig)
                result[2].setdefault("keyset_kind", key_kind)
                result = (result[0], result[1], result[2])
        except Exception:
            pass

        return result
    def __fit(self, parameters, config):
        cfg: Dict[str, Any] = dict(config or {})

        try:
            order: Optional[Iterable[str]] = list(cfg.get("keys_prog", []))
        except Exception:
            order = None

        send_full = bool(cfg.get("send_full_local_state", False))
        self._payload_keys = (self.local_full_keys if send_full else (order or self.local_sd_keys))

        snip_mask = cfg.get("snip_mask", None)
        if isinstance(snip_mask, str):
            try:
                import ast
                _ = ast.literal_eval(snip_mask)
            except Exception:
                pass

        self.set_parameters(parameters, keys_override=order or self.local_sd_keys)

        need_flag = bool(cfg.get("need_bn_recal", False)) or bool(getattr(self, "_need_bn_recal", False))
        if need_flag:
            try:
                src = str(cfg.get("bn_calib_source", "val")).lower()
                if src in ("val", "server_val"):
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")
                elif src == "train":
                    loader = self._build_loader_from_config("train") or self._build_loader_from_config("val")
                else:
                    loader = self._build_loader_from_config("val") or self._build_loader_from_config("train")

                if loader is not None:
                    device = next(self.net.parameters()).device
                    bn_batches = max(1, int(cfg.get("bn_calib_batches", 20)))
                    try:
                        n_avail = len(loader)
                        if isinstance(n_avail, int) and n_avail > 0:
                            bn_batches = min(bn_batches, n_avail)
                    except Exception:
                        pass

                    recalibrate_bn(
                        self.net,
                        loader,
                        device=device,
                        num_batches=bn_batches,
                        max_per_batch=256,
                        reset_running_stats=False,
                        log_prefix=f"[client {self.cid}] "
                    )
                    print(f"[client {self.cid}] BN recalibration done (src={src}, batches={bn_batches}).")
                else:
                    print(f"[client {self.cid}] BN recalibration skipped (no calibration loader).")
            except Exception as e:
                print(f"[client {self.cid}] BN recalibration skipped ({e}).")
            finally:
                self._need_bn_recal = False

        prev_depth = getattr(self, "depth_training", False)
        self.depth_training = True
        try:
            self.net.train()
            result = super().fit(parameters, cfg)
        finally:
            self.depth_training = prev_depth

        try:
            from hashlib import sha1
            ks = getattr(self, "_payload_keys", self.local_sd_keys)
            key_sig = sha1("|".join(ks).encode()).hexdigest()[:10]
            key_kind = "full" if set(ks) == set(self.local_full_keys) else "train"
            width = float(getattr(self, "width_scale", 1.0))

            if hasattr(result, "metrics") and isinstance(result, dict):
                result.setdefault("width_scale", width)
                result.setdefault("key_sig", key_sig)
                result.setdefault("keyset_kind", key_kind)
            elif isinstance(result, tuple) and len(result) == 3 and isinstance(result[2], dict):
                result[2].setdefault("width_scale", width)
                result[2].setdefault("key_sig", key_sig)
                result[2].setdefault("keyset_kind", key_kind)
                result = (result[0], result[1], result[2])
        except Exception:
            pass

        return result
