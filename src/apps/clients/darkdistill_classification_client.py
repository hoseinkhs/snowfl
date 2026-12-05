from __future__ import annotations

import json
import math
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from src.apps.clients.reefl_classification_client import ReeFLClassificationClient


class DarkDistillClassificationClient(ReeFLClassificationClient):
    def __init__(self, *args, **kwargs):
        self._dd_num_bins = int(kwargs.pop("dd_num_bins", kwargs.pop("num_bins", 4)))
        self._dd_local_scheme = str(
            kwargs.pop("dd_local_scheme", kwargs.pop("local_scheme", "none"))
        )
        super().__init__(*args, **kwargs)
        try:
            self._dd_num_classes = int(self.net.exit_heads[0].fc.out_features)
        except Exception:
            try:
                self._dd_num_classes = int(self.net_config.args["num_classes"])
            except Exception:
                self._dd_num_classes = 10

    def _compute_difficulty_distributions(self):
        c = int(self._dd_num_classes)
        r = int(self._dd_num_bins)
        device = self.device

        try:
            loader = self.dataloader(
                data_pool="train",
                cid=self.cid,
                partition="train",
                batch_size=int(self.batch_size),
                num_workers=0,
                shuffle=False,
                augment=False,
            )
        except Exception:
            return (np.ones(r) / r, np.ones(c) / c)

        self.net.to(device)
        self.net.eval()

        all_losses: List[float] = []
        class_hist = np.zeros(c, dtype=np.float64)

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                if images.dim() == 4 and images.size(1) == 1:
                    images = images.expand(-1, 3, images.shape[2], images.shape[3])
                if labels.dim() > 1:
                    labels = labels[:, -1]

                outs = self.net(images)
                if torch.is_tensor(outs):
                    outs = [outs]
                first = outs[0]
                if isinstance(first, torch.Tensor) and first.dim() == 3:
                    first = first[:, -2, :] if first.shape[1] >= 2 else first[:, -1, :]
                ce1 = F.cross_entropy(first, labels, reduction="none")
                all_losses.extend(ce1.detach().cpu().numpy().tolist())

                lab = labels.detach().cpu().numpy().reshape(-1)
                lab = lab[(lab >= 0) & (lab < c)]
                class_hist += np.bincount(lab, minlength=c).astype(np.float64)

        from src.server.strategies.darkdistill_utils import quantize_difficulty

        if len(all_losses) == 0:
            return (np.ones(r) / r, np.ones(c) / c)
        _idx, _lower, p_d = quantize_difficulty(np.asarray(all_losses), c=c, r=r)

        p_y = (
            class_hist / class_hist.sum() if class_hist.sum() > 0 else (np.ones(c) / c)
        )
        return (p_d, p_y)

    def fit(self, parameters, config):
        payload, num_examples, metrics = super().fit(parameters, config)

        try:
            p_d, p_y = self._compute_difficulty_distributions()
            metrics = dict(metrics or {})
            metrics["pkd"] = json.dumps([float(x) for x in np.asarray(p_d).reshape(-1)])
            metrics["pky"] = json.dumps([float(x) for x in np.asarray(p_y).reshape(-1)])
            metrics["lid"] = int(self.lid)
        except Exception as e:
            metrics = dict(metrics or {})
            metrics["lid"] = int(self.lid)
            metrics["dd_diff_error"] = str(e)[:120]

        return payload, num_examples, metrics
