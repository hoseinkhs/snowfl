from typing import Dict, List
import numpy as np
import random

class DynamicGrouper:
    def __init__(
        self,
        n_clients: int,
        n_groups: int,
        score_fn=None,
        group_fn=None,
        random_regroup=False,
        rng: random.Random = None,
    ):
        self.n_clients   = n_clients
        self.n_groups    = n_groups
        self.random_regroup = random_regroup
        self.rng = rng or random.Random()

        self.score_fn = score_fn or self._dummy_score_fn
        self.group_fn = group_fn or self._quantile_grouping

        self.latest_scores: Dict[str, float] = {}
        self.latest_groups: Dict[str, int]   = {str(cid): 0 for cid in range(n_clients)}

    def on_round_end(
        self,
        rnd: int,
        client_metrics: List[Dict[str, float]],
    ) -> None:
        if self.random_regroup:
            self.latest_groups = self._balanced_random_groups()
            return

        self.latest_scores = self.score_fn(client_metrics)

        self.latest_groups = self.group_fn(self.latest_scores, self.n_groups)

    def get_group_map(self) -> Dict[str, int]:
        return self.latest_groups

    @staticmethod
    def _dummy_score_fn(client_metrics: List[Dict[str, float]]) -> Dict[str, float]:
        return {m.get("cid"): m.get("accuracy", 0.5) for m in client_metrics}

    @staticmethod
    def _quantile_grouping(scores: Dict[str, float], n_groups: int) -> Dict[str, int]:
        cids, vals = zip(*scores.items())
        ranks      = np.argsort(np.argsort(-np.array(vals)))
        quantiles  = np.floor(ranks * n_groups / len(scores)).astype(int)
        return {cid: int(q) for cid, q in zip(cids, quantiles)}

    def _balanced_random_groups(self) -> Dict[str, int]:
        cids = list(map(str, range(self.n_clients)))
        self.rng.shuffle(cids)

        base   = self.n_clients // self.n_groups
        extra  = self.n_clients % self.n_groups
        groups = {}
        idx    = 0
        for g in range(self.n_groups):
            sz = base + (1 if g < extra else 0)
            for _ in range(sz):
                groups[cids[idx]] = g
                idx += 1
        return groups

def owen_value_score_fn(client_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    rng = random.Random(23)
    return {m.get("cid"): rng.random() for m in client_metrics}
