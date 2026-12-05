import numpy as np
import logging
from typing import List, Optional

from src.server.strategies.valuations import ClientValuation

logger = logging.getLogger(__name__)


class NormBasedValuation(ClientValuation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def evaluate(
        self,
        current_weights: List[np.ndarray],
        weights_1: List[List[np.ndarray]],
        client_samples: List[int],
        client_ids: Optional[List[str]] = None,
        strategy=None,
        **kwargs,
    ) -> dict:
        num_clients = len(weights_1)
        if client_ids is None:
            client_ids = [str(i) for i in range(num_clients)]

        scores = {}
        for idx, (cw, cid) in enumerate(zip(weights_1, client_ids)):
            delta_norm = 0.0
            for j, (local_w, global_w) in enumerate(zip(cw, current_weights)):
                if local_w.shape == global_w.shape:
                    delta_norm += float(np.sum((local_w - global_w) ** 2))
            scores[cid] = max(1e-8, np.sqrt(delta_norm))

        vals = list(scores.values())
        mean_v = np.mean(vals) if vals else 1.0
        if mean_v > 0:
            scores = {k: v / mean_v for k, v in scores.items()}

        if strategy is not None:
            strategy._owen_values = scores

        logger.info(f"[NormValuation] Scored {len(scores)} clients by update norm")
        return {"norm_scores": list(scores.values())}


class LossBasedValuation(ClientValuation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def evaluate(
        self,
        current_weights: List[np.ndarray],
        weights_1: List[List[np.ndarray]],
        client_samples: List[int],
        client_ids: Optional[List[str]] = None,
        strategy=None,
        **kwargs,
    ) -> dict:
        num_clients = len(weights_1)
        if client_ids is None:
            client_ids = [str(i) for i in range(num_clients)]

        deltas = []
        shared_idxs = []
        for j in range(len(current_weights)):
            if all(
                len(w) > j and w[j].shape == current_weights[j].shape
                for w in weights_1
            ):
                shared_idxs.append(j)

        for cw in weights_1:
            parts = []
            for j in shared_idxs:
                parts.append((cw[j] - current_weights[j]).flatten())
            deltas.append(np.concatenate(parts) if parts else np.zeros(1))

        total_n = sum(client_samples)
        agg = sum(
            d * (n / total_n) for d, n in zip(deltas, client_samples)
        )
        agg_norm = np.linalg.norm(agg)

        scores = {}
        if agg_norm < 1e-12:
            for cid in client_ids:
                scores[cid] = 1.0
        else:
            agg_dir = agg / agg_norm
            for idx, (delta, cid) in enumerate(zip(deltas, client_ids)):
                d_norm = np.linalg.norm(delta)
                if d_norm < 1e-12:
                    scores[cid] = 0.0
                else:
                    cos_sim = float(np.dot(delta, agg_dir) / d_norm)
                    scores[cid] = max(0.0, cos_sim)

        vals = list(scores.values())
        mean_v = np.mean(vals) if vals else 1.0
        if mean_v > 0:
            scores = {k: v / mean_v for k, v in scores.items()}

        if strategy is not None:
            strategy._owen_values = scores

        logger.info(f"[LossValuation] Scored {len(scores)} clients by alignment")
        return {"loss_scores": list(scores.values())}
