import torch
import numpy as np
from copy import deepcopy
from src.apps import ReeFLClassificationApp
from src.utils import get_func_from_config
from src.apps.clients import ree_early_exit_test

class ScaleFLClassificationApp(ReeFLClassificationApp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_eval_fn(self):
        def evaluate(*args):
            if len(args) < 2:
                raise TypeError("evaluate expects at least (weights, partition)")

            import numpy as np
            import torch
            from copy import deepcopy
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

            cfg_dev = getattr(getattr(self.ckp.config, "app", {}), "eval_fn", None)
            cfg_dev = getattr(cfg_dev, "device", None) if cfg_dev is not None else None
            if cfg_dev is not None:
                device = str(cfg_dev)
            else:
                device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"

            if device.startswith("cuda") and torch.cuda.is_available():
                torch.backends.cudnn.benchmark = (__import__("os").environ.get("SNOWFL_DETERMINISTIC","0") != "1")

            net_cfg  = self.ckp.config.models.net
            arch_fn  = get_func_from_config(net_cfg)
            net_args = deepcopy(net_cfg.args)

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
            net_args["width_scale"]    = float(width_scale)
            net_args["last_exit_only"] = False

            is_snip_exit = False
            try:
                pruning_mode = getattr(self.ckp.config.app.args, "pruning_mode", [])
                if isinstance(pruning_mode, str):
                    import ast as _ast
                    pruning_mode = _ast.literal_eval(pruning_mode) if pruning_mode.startswith("[") else [pruning_mode]
                else:
                    pruning_mode = list(pruning_mode)

                is_snip_exit = (
                    exit_i is not None
                    and exit_i < len(pruning_mode)
                    and str(pruning_mode[exit_i]).lower() == "snip"
                )
            except Exception:
                pass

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
                    print(f"[EVAL]exit {exit_i}: WARNING - No SNIP mask found in ckp! "
                          f"Available: _snip_masks_by_exit={list(getattr(self.ckp, '_snip_masks_by_exit', {}).keys())}, "
                          f"_snip_mask_cache={list(getattr(self.ckp, '_snip_mask_cache', {}).keys())}")
                else:
                    conv1_ch = len(snip_mask.get('conv1', [])) if 'conv1' in snip_mask else '?'
                    print(f"[EVAL]exit {exit_i}: SNIP mask found with {len(snip_mask)} layers, conv1={conv1_ch}ch")

            print(
                f"[EVAL]exit {exit_i}: "
                f"{'SNIP exit (mask ' + ('found' if snip_mask else 'MISSING') + ')' if is_snip_exit else 'non-SNIP'}, "
                f"Building model with width_scale={width_scale}, depth={int(blk_to_exit)+1}"
            )

            model  = arch_fn(device=device, **net_args).eval()


            print(
                f"[EVAL]exit {exit_i}: "
                f"Built model has {len(list(model.state_dict().keys()))} keys, "
                f"conv1.weight shape={model.conv1.weight.shape if hasattr(model, 'conv1') else '?'}"
            )

            if local_keys is None:
                train_keys_all = list(model.trainable_state_dict_keys)
                full_keys_all  = list(model.state_dict().keys())
                head_pref = f"exit_heads.{exit_i}."
                progressive_train_keys = [k for k in train_keys_all if (not k.startswith("exit_heads.")) or k.startswith(head_pref)]
                progressive_full_keys  = [k for k in full_keys_all  if (not k.startswith("exit_heads."))  or k.startswith(head_pref)]

                if len(weights) == len(progressive_train_keys):
                    keys_in = progressive_train_keys
                    payload_kind = "train"
                elif len(weights) == len(progressive_full_keys):
                    keys_in = progressive_full_keys
                    payload_kind = "full"
                else:
                    raise AssertionError(
                        f"[ScaleFL/eval] len(weights)={len(weights)} doesn't match "
                        f"train={len(progressive_train_keys)} or full={len(progressive_full_keys)} "
                        f"(exit_i={exit_i}, depth={int(blk_to_exit)+1}, width_scale={width_scale})"
                    )
            else:
                keys_in = list(local_keys)
                payload_kind = f"provided({len(keys_in)})"

            sd = model.state_dict()
            def _to_tensor(x):
                if torch.is_tensor(x): return x.detach()
                return torch.from_numpy(np.asarray(x))

            def _fit_shape(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
                src = src.to(device=tgt.device, dtype=tgt.dtype, non_blocking=True)
                if list(src.shape) == list(tgt.shape):
                    return src
                slices = [slice(0, min(s, t)) for s, t in zip(src.shape, tgt.shape)]
                out = torch.zeros_like(tgt)
                out[tuple(slices)] = src[tuple(slices)]
                return out

            for k, w in zip(keys_in, weights):
                if k not in sd:
                    continue
                sd[k] = _fit_shape(_to_tensor(w), sd[k])

            model.load_state_dict(sd, strict=False)

            try:
                _esd = model.state_dict()
                for _ek in ["conv1.weight", "bn1.weight", "bn1.bias"]:
                    if _ek in _esd:
                        _ev = _esd[_ek].detach().float()
                        print(f"[DIAG3][EVAL][exit={exit_i}][AFTER_LOAD] {_ek}: "
                              f"shape={list(_ev.shape)} abs_mean={_ev.abs().mean():.6f} "
                              f"std={_ev.std():.6f}")
                for _enm, _em in model.named_modules():
                    if isinstance(_em, torch.nn.modules.batchnorm._BatchNorm) and _enm == "bn1":
                        _erm = getattr(_em, "running_mean", None)
                        _erv = getattr(_em, "running_var", None)
                        print(f"[DIAG3][EVAL][exit={exit_i}][AFTER_LOAD] BN '{_enm}': "
                              f"track={_em.track_running_stats} "
                              f"has_rm={_erm is not None} has_rv={_erv is not None} "
                              f"nf={_em.num_features}")
                        break
                _head_key = f"exit_heads.{exit_i}.fc.weight"
                _head_keys = [k for k in _esd if k.startswith(f"exit_heads.{exit_i}.")]
                if _head_keys:
                    _hk0 = _head_keys[0]
                    print(f"[DIAG3][EVAL][exit={exit_i}][AFTER_LOAD] head keys={len(_head_keys)}, "
                          f"first={_hk0} abs_mean={_esd[_hk0].float().abs().mean():.6f}")
                else:
                    print(f"[DIAG3][EVAL][exit={exit_i}][AFTER_LOAD] NO exit head keys found!")
            except Exception as _ed3:
                print(f"[DIAG3][EVAL][exit={exit_i}] diag error: {_ed3}")

            if is_snip_exit and snip_mask is not None:
                try:
                    from src.models.vit_prune_utils import model_is_vit_blocks
                    if hasattr(model, "gru_layers"):
                        import torch as _t_gru
                        from src.models.gru_prune_utils import hard_prune_gru_layers
                        _mask = snip_mask if isinstance(snip_mask, dict) else {}
                        _n = len(model.gru_layers)
                        _keep = []
                        for _k in range(_n):
                            _H = int(model.gru_layers[_k].hidden_size)
                            _idx = _mask.get(f"gru_layers.{_k}")
                            _keep.append(_t_gru.arange(_H, dtype=_t_gru.long) if not _idx
                                         else _t_gru.tensor(sorted(int(i) for i in _idx), dtype=_t_gru.long))
                        model = model.cpu()
                        model = hard_prune_gru_layers(model, _keep, adjust_exit_heads=True)
                        model = model.to(device).eval()
                        print(
                            f"[EVAL][SNIP][GRU] exit={exit_i}: hard_prune_gru_layers applied! "
                            f"hidden={[int(g.hidden_size) for g in model.gru_layers]}"
                        )
                    elif model_is_vit_blocks(model):
                        from src.models.vit_prune_utils import hard_prune_vit
                        model = model.cpu()
                        model = hard_prune_vit(model, snip_mask)
                        model = model.to(device).eval()
                        try:
                            _a0 = model.blocks[0].attn
                            print(
                                f"[EVAL][SNIP][ViT] exit={exit_i}: hard_prune_vit applied! "
                                f"block0 attn.q.out={_a0.q.out_features} mlp.fc1.out="
                                f"{model.blocks[0].mlp.fc1.out_features}"
                            )
                        except Exception:
                            print(f"[EVAL][SNIP][ViT] exit={exit_i}: hard_prune_vit applied!")
                    else:
                        from src.models.snip_utils import hard_prune_resnet
                        from src.models.model_utils import retarget_exit_preconv_bns

                        model = model.cpu()
                        model = hard_prune_resnet(
                            model, snip_mask,
                            patch_sample=None, patch_loader=None,
                            width_scale=(float(width_scale) if width_scale is not None else None),
                        )
                        retarget_exit_preconv_bns(model, verbose=False)
                        model = model.to(device).eval()

                        conv1_ch = model.conv1.out_channels if hasattr(model, 'conv1') else '?'
                        print(
                            f"[EVAL][SNIP] exit={exit_i}: Structural pruning applied! "
                            f"conv1.out_channels={conv1_ch}"
                        )
                except Exception as prune_err:
                    import traceback
                    print(f"[EVAL][SNIP] exit={exit_i}: structural prune FAILED: {prune_err}")
                    traceback.print_exc()

                try:
                    _psd = model.state_dict()
                    for _pk in ["conv1.weight", "bn1.weight"]:
                        if _pk in _psd:
                            _pv = _psd[_pk].detach().float()
                            print(f"[DIAG4][EVAL][exit={exit_i}][AFTER_PRUNE] {_pk}: "
                                  f"shape={list(_pv.shape)} abs_mean={_pv.abs().mean():.6f}")
                    for _pnm, _pm in model.named_modules():
                        if isinstance(_pm, torch.nn.modules.batchnorm._BatchNorm) and _pnm == "bn1":
                            _prm = getattr(_pm, "running_mean", None)
                            _prv = getattr(_pm, "running_var", None)
                            print(f"[DIAG4][EVAL][exit={exit_i}][AFTER_PRUNE] BN '{_pnm}': "
                                  f"track={_pm.track_running_stats} "
                                  f"has_rm={_prm is not None} has_rv={_prv is not None}")
                            if _prm is not None:
                                print(f"[DIAG4][EVAL][exit={exit_i}][AFTER_PRUNE] BN rm_mean={_prm.mean():.6f} "
                                      f"rv_mean={_prv.mean():.6f}")
                            break
                except Exception as _ed4:
                    print(f"[DIAG4] error: {_ed4}")

            data_cfg = self.ckp.config.data
            data_cls = get_func_from_config(data_cfg)
            dataset  = data_cls(self.ckp, **data_cfg.args)

            dl_kwargs = dict(
                data_pool="server",
                partition=partition,
                batch_size=int(self.ckp.config.app.eval_fn.batch_size),
                augment=False,
                num_workers=(4 if str(device).startswith("cuda") else 0),
            )

            testloader = dataset.get_dataloader(**dl_kwargs)

            try:
                import os as _os_bn
                from src.models.snip_utils import recalibrate_bn
                _has_track_false = any(
                    isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                    and not getattr(m, "track_running_stats", True)
                    for m in model.modules()
                )
                if _has_track_false and _os_bn.environ.get("SCALEFL_EVAL_BN_RECAL", "0") == "1":
                    calib_loader = None
                    try:
                        _calib_kwargs = dict(dl_kwargs)
                        _calib_kwargs["partition"] = "val"
                        calib_loader = dataset.get_dataloader(**_calib_kwargs)
                    except Exception as _ce:
                        print(f"[EVAL][neutral] exit={exit_i}: no server 'val' loader for BN calib ({_ce}); "
                              f"SKIPPING recal (batch-stats) - test never used for calibration")
                    if calib_loader is not None:
                        recalibrate_bn(
                            model, calib_loader,
                            device=str(device),
                            num_batches=50,
                            reset_running_stats=True,
                            log_prefix=f"[EVAL][neutral] exit={exit_i}: ",
                        )
                        model.eval()
                        print(f"[EVAL][neutral] exit={exit_i}: BN recalibrated on server/val (test untouched)")
            except Exception as bn_err:
                print(f"[EVAL][neutral] exit={exit_i}: BN recal failed: {bn_err}")

            try:
                for _fnm, _fm in model.named_modules():
                    if isinstance(_fm, torch.nn.modules.batchnorm._BatchNorm) and _fnm == "bn1":
                        _frm = getattr(_fm, "running_mean", None)
                        _frv = getattr(_fm, "running_var", None)
                        print(f"[DIAG5][EVAL][exit={exit_i}][PRE_INFER] BN '{_fnm}': "
                              f"track={_fm.track_running_stats} training={_fm.training} "
                              f"has_rm={_frm is not None} has_rv={_frv is not None}")
                        if _frm is not None:
                            print(f"[DIAG5][EVAL][exit={exit_i}][PRE_INFER] BN rm_abs={_frm.abs().mean():.6f} "
                                  f"rv_mean={_frv.mean():.6f}")
                        break
                _tb_iter = iter(testloader)
                _txb, _tyb = next(_tb_iter)
                try: _ddev = next(model.parameters()).device
                except StopIteration: _ddev = device
                _txb = _txb.to(_ddev)
                _tyb = _tyb.to(_ddev)
                model.eval()
                with torch.no_grad():
                    _tout = model(_txb[:32])
                    if isinstance(_tout, (tuple, list)):
                        _tout = _tout[min(exit_i, len(_tout)-1)]
                    if isinstance(_tout, dict):
                        _tout = _tout.get(exit_i, list(_tout.values())[-1])
                    _tpred = _tout.argmax(dim=1)
                    _tcorr = (_tpred == _tyb[:32]).sum().item()
                    _tconf = torch.softmax(_tout, dim=1)
                    _tmax_conf = _tconf.max(dim=1)[0].mean().item()
                    _tentropy = -((_tconf * (_tconf + 1e-9).log()).sum(dim=1)).mean().item()
                    print(f"[DIAG5][EVAL][exit={exit_i}][FIRST_BATCH] "
                          f"correct={_tcorr}/32 "
                          f"mean_max_conf={_tmax_conf:.4f} "
                          f"mean_entropy={_tentropy:.4f} "
                          f"logit_abs_mean={_tout.abs().mean():.4f} "
                          f"logit_std={_tout.std():.4f} "
                          f"pred_dist={[int((_tpred == c).sum()) for c in range(min(10, _tout.shape[1]))]}")
                del _tb_iter
            except Exception as _ed5:
                print(f"[DIAG5] error: {_ed5}")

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

            print(
                f"[EVAL][{partition}] exit={exit_i} (used={use_key}) "
                f"depth={int(blk_to_exit)+1} width_scale={width_scale:.3f} "
                f"payload_len={len(weights)} prog_keys={len(keys_in)} dev={device} -> "
                f"loss={loss:.4f} acc={acc:.2f}"
            )

            del model, sd
            try:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass

            return loss, metrics

        return evaluate
