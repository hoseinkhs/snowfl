from __future__ import annotations

from functools import partial
from typing import List, Optional, Sequence

import math
import torch
import torch.nn as nn

from src.models.reefl_vit import Block, PatchEmbed
from src.models.adapter_nets import ssf_ada

import logging
logger = logging.getLogger(__name__)


class _TierMod(nn.Module):
    def __init__(self, full_depth: int, max_exits: int, dim: int):
        super().__init__()
        self.s1 = nn.Parameter(torch.ones(full_depth, dim))
        self.b1 = nn.Parameter(torch.zeros(full_depth, dim))
        self.s2 = nn.Parameter(torch.ones(full_depth, dim))
        self.b2 = nn.Parameter(torch.zeros(full_depth, dim))
        self.es = nn.Parameter(torch.ones(max_exits, dim))
        self.eb = nn.Parameter(torch.zeros(max_exits, dim))

_DEIT_SD_CACHE: dict = {}


def _load_deit_pretrained(model, embed_dim: int, depth: int) -> int:
    try:
        if "sd" not in _DEIT_SD_CACHE:
            import timm
            src = timm.create_model("deit_small_patch16_224", pretrained=True)
            _DEIT_SD_CACHE["sd"] = {k: v.detach().cpu() for k, v in src.state_dict().items()}
        sd = _DEIT_SD_CACHE["sd"]
        msd = model.state_dict()
        loaded = 0
        with torch.no_grad():
            for k, v in sd.items():
                mt = msd.get(k)
                if mt is not None and mt.dim() == v.dim() and \
                        all(ms <= vs for ms, vs in zip(mt.shape, v.shape)):
                    mt.copy_(v[tuple(slice(0, s) for s in mt.shape)]); loaded += 1
            for i in range(min(int(depth), 12)):
                p = f"blocks.{i}."
                qw, qb = sd.get(p + "attn.qkv.weight"), sd.get(p + "attn.qkv.bias")
                if qw is None:
                    continue
                per = qw.shape[0] // 3
                for j, part in enumerate(("q", "k", "v")):
                    wk, bk = p + f"attn.{part}.weight", p + f"attn.{part}.bias"
                    if wk in msd:
                        do, di = msd[wk].shape
                        if do <= per and di <= qw.shape[1]:
                            blk = qw[j * per:(j + 1) * per]
                            msd[wk].copy_(blk[:do, :di]); loaded += 1
                            msd[bk].copy_(qb[j * per:(j + 1) * per][:do]); loaded += 1
            en_idx = [int(k.split(".")[1]) for k in msd
                      if k.startswith("exit_norms.") and k.endswith(".weight")]
            if en_idx and "norm.weight" in sd:
                last = max(en_idx); D = msd[f"exit_norms.{last}.weight"].shape[0]
                if D <= sd["norm.weight"].shape[0]:
                    msd[f"exit_norms.{last}.weight"].copy_(sd["norm.weight"][:D])
                    msd[f"exit_norms.{last}.bias"].copy_(sd["norm.bias"][:D]); loaded += 2
        model.load_state_dict(msd)
        return loaded
    except Exception as e:
        logger.warning(f"[snowfl_vit] pretrained DeiT load failed ({e}); using random init")
        return 0


def _trunc_normal_(t, std=0.02):
    nn.init.trunc_normal_(t, std=std)


class SNOWFLVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 64,
        patch_size: int = 8,
        in_chans: int = 3,
        num_classes: int = 200,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        ee_layer_locations: Optional[Sequence[int]] = None,
        depth_truncate: Optional[int] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        pertier_ln: str = "off",
        num_tiers: int = 4,
        full_depth: int = 12,
        max_exits: int = 4,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim {embed_dim} not divisible by num_heads {num_heads}"
        )
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        if ee_layer_locations is None:
            ee_layer_locations = [
                int(round((i + 1) * depth / 4)) - 1 for i in range(4)
            ]
        ee = list(ee_layer_locations)
        assert ee[-1] == depth - 1, (
            f"last exit must be at depth-1={depth - 1}, got {ee[-1]}"
        )
        self.depth = int(depth)
        self.ee_layer_locations = ee
        self.num_exits = len(ee)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)

        if depth_truncate is None:
            depth_truncate = depth
        assert 1 <= depth_truncate <= depth
        self.depth_truncate = int(depth_truncate)

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            )
            for i in range(depth)
        ])
        self.exit_norms = nn.ModuleList([
            norm_layer(embed_dim) for _ in range(self.num_exits)
        ])
        self.exit_heads = nn.ModuleList([
            nn.Linear(embed_dim, num_classes) for _ in range(self.num_exits)
        ])

        _trunc_normal_(self.pos_embed, std=0.02)
        _trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

        self.pertier_ln_mode = str(pertier_ln or "off").lower()
        self.num_tiers = int(num_tiers)
        self.tier_id = self.num_exits - 1
        if self.pertier_ln_mode != "off":
            _n_ln = sum(1 for m in self.modules() if isinstance(m, nn.LayerNorm))
            if _n_ln == 0:
                logger.warning(
                    "[PERTIER-LN][WARNING] SNOWFL_VIT_PERTIER_LN=%s but this model has "
                    "ZERO nn.LayerNorm modules -> the per-tier norm modulation has NOTHING "
                    "to modulate and is a SILENT NO-OP. Check the backbone.",
                    self.pertier_ln_mode,
                )
            if not (0 <= self.tier_id < self.num_tiers):
                raise RuntimeError(
                    f"[PERTIER-LN] tier_id={self.tier_id} out of range "
                    f"[0,{self.num_tiers}) -> two tiers would share a copy."
                )
            if self.depth > int(full_depth):
                raise RuntimeError(
                    f"[PERTIER-LN] depth={self.depth} > full_depth={full_depth}"
                )
            if self.num_exits > int(max_exits):
                raise RuntimeError(
                    f"[PERTIER-LN] num_exits={self.num_exits} > max_exits={max_exits}"
                )
            self.tier_mod = nn.ModuleList([
                _TierMod(int(full_depth), int(max_exits), self.embed_dim)
                for _ in range(self.num_tiers)
            ])
            _groups = (2 * self.depth_truncate + self.num_exits
                       if self.pertier_ln_mode == "all" else self.num_exits)
            logger.info(
                f"[PERTIER-LN] tier={self.tier_id}/{self.num_tiers} mode={self.pertier_ln_mode} "
                f"kept {_groups} LayerNorm groups per-tier "
                f"(shared LN modules seen={_n_ln}, depth={self.depth}, dim={self.embed_dim})"
            )
            print(
                f"[PERTIER-LN] tier={self.tier_id}/{self.num_tiers} mode={self.pertier_ln_mode} "
                f"kept {_groups} LayerNorm groups per-tier (LN modules={_n_ln})",
                flush=True,
            )

        self.all_state_dict_keys = list(self.state_dict().keys())
        self.trainable_state_dict_keys = [
            n for n, p in self.named_parameters() if p.requires_grad
        ]
        self.active_exit: Optional[int] = None

        self.blks_to_exit = list(self.ee_layer_locations)
        self.no_of_exits = self.num_exits

        self.flops_mode = False

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def _active_exits(self) -> List[int]:
        return [
            k for k, blk_idx in enumerate(self.ee_layer_locations)
            if blk_idx < self.depth_truncate
        ]

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = x + self.pos_embed[:, : x.size(1)]
        x = self.pos_drop(x)

        active = set(self._active_exits())
        blk_to_exits: dict = {}
        for k, blk_idx in enumerate(self.ee_layer_locations):
            if k in active:
                blk_to_exits.setdefault(blk_idx, []).append(k)

        outputs: List[torch.Tensor] = [None] * self.num_exits
        _tm = getattr(self, "tier_mod", None)
        tm = _tm[self.tier_id] if _tm is not None else None
        blk_on = (tm is not None and self.pertier_ln_mode == "all")
        for i in range(self.depth_truncate):
            blk = self.blocks[i]
            if blk_on:
                x = x + blk.drop_path1(blk.attn(ssf_ada(blk.norm1(x), tm.s1[i], tm.b1[i])))
                x = x + blk.drop_path2(blk.mlp(ssf_ada(blk.norm2(x), tm.s2[i], tm.b2[i])))
            else:
                x = self.blocks[i](x)
            if i in blk_to_exits:
                for k in blk_to_exits[i]:
                    feat = self.exit_norms[k](x[:, 0])
                    if tm is not None:
                        feat = ssf_ada(feat, tm.es[k], tm.eb[k])
                    outputs[k] = self.exit_heads[k](feat)
        outputs = [o for o in outputs if o is not None]

        if self.flops_mode:
            return torch.cat(outputs, dim=-1)
        return outputs


def snowfl_vit(
    *,
    img_size: int = 64,
    patch_size: int = 8,
    in_chans: int = 3,
    num_classes: int = 200,
    full_num_heads: int = 6,
    full_head_dim: int = 64,
    drop_path_rate: float = 0.1,
    depth: int = 12,
    width_scale: float = 1.0,
    ee_layer_locations: Optional[Sequence[int]] = None,
    blks_to_exit: Optional[Sequence[int]] = None,
    no_of_exits: Optional[int] = None,
    device: str = "cpu",
    pretrained: bool = False,
    pertier_ln: Optional[str] = None,
    num_tiers: int = 4,
    full_depth: int = 12,
    max_exits: int = 4,
    allow_dup_exits: bool = True,
    **unused,
) -> nn.Module:
    assert 0 < width_scale <= 1.0, f"bad width_scale {width_scale}"
    import os as _os_vs
    if _os_vs.environ.get("SNOWFL_VIT_SNIP", "0") == "1":
        heads = int(full_num_heads)
        embed_dim = int(full_num_heads) * int(full_head_dim)
    else:
        heads = max(1, int(round(width_scale * full_num_heads)))
        embed_dim = heads * full_head_dim

    ee = list(ee_layer_locations or blks_to_exit or [])
    if not ee:
        ee = [depth - 1]
    ee = [(depth - 1) if int(b) == -1 else int(b) for b in ee]
    ee = [b for b in ee if b < depth]
    if not ee:
        ee = [depth - 1]
    if ee[-1] != depth - 1:
        ee = ee + [depth - 1]

    _m = (pertier_ln or _os_vs.environ.get("SNOWFL_VIT_PERTIER_LN", "off")).lower()
    _m = {"0": "off", "1": "all", "2": "exits"}.get(_m, _m)
    if _m not in ("off", "exits", "all"):
        raise ValueError(
            f"SNOWFL_VIT_PERTIER_LN must be off|exits|all|0|1|2, got {_m!r}"
        )

    model = SNOWFLVisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        ee_layer_locations=ee,
        depth_truncate=depth,
        drop_path_rate=drop_path_rate,
        pertier_ln=_m,
        num_tiers=num_tiers,
        full_depth=full_depth,
        max_exits=max_exits,
    )
    if bool(pretrained):
        n = _load_deit_pretrained(model, embed_dim, depth)
        if n:
            logger.info(f"[snowfl_vit] pretrained DeiT-Small applied: {n} tensors "
                        f"(blocks+cls); patch_embed/pos_embed/exit-heads re-init")
    if device != "cpu":
        model = model.to(device)
    return model


def snowfl_vit_for_tier(*, depth_truncate: Optional[int] = None,
                        full_depth: int = 12, **kwargs) -> nn.Module:
    depth = int(depth_truncate) if depth_truncate is not None else int(full_depth)
    return snowfl_vit(depth=depth, **kwargs)
