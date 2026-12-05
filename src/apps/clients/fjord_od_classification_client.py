from __future__ import annotations

import math
import random

import torch
import torch.nn as nn

from src.apps.clients.scalefl_classification_client import ScaleFLClassificationClient


class FjORDODClient(ScaleFLClassificationClient):
    _OD_FRACS = (0.5, 0.75, 1.0)

    def __init__(self, cid, lid, width_scale, *args, **kwargs):
        for _k in ("know_distill", "p_s", "fjord_fixed_p", "max_p"):
            kwargs.pop(_k, None)
        super().__init__(cid, lid, width_scale, *args, **kwargs)
        self._od_on = False
        self._od_q = 1.0
        self._od_handles = []
        try:
            self._od_rng = random.Random(20260607 + int(cid))
        except Exception:
            self._od_rng = random.Random(20260607)

    def _od_install(self):
        net = self.net

        def _pre(_mod, _inp):
            if self._od_on:
                self._od_q = float(self._od_rng.choice(self._OD_FRACS))

        def _conv_hook(_mod, _inp, out):
            if (not self._od_on) or self._od_q >= 0.999 or not torch.is_tensor(out):
                return out
            if out.dim() != 4:
                return out
            C = int(out.shape[1])
            keep = max(1, math.ceil(self._od_q * C))
            if keep >= C:
                return out
            mask = out.new_zeros((1, C, 1, 1))
            mask[:, :keep] = 1.0
            return out * mask

        self._od_handles.append(net.register_forward_pre_hook(_pre))
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                self._od_handles.append(m.register_forward_hook(_conv_hook))

    def _od_remove(self):
        for h in self._od_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._od_handles = []

    def fit(self, parameters, config):
        self._od_install()
        self._od_on = True
        try:
            return super().fit(parameters, config)
        finally:
            self._od_on = False
            self._od_remove()
