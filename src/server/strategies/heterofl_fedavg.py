from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from flwr.common import Parameters, FitRes, Scalar, weights_to_parameters
from flwr.server.client_proxy import ClientProxy

from src.server.strategies import EarlyExitFedAvgSC
from .scalefl_fedavg import ScaleFLFedAvg

logger = logging.getLogger(__name__)


class HeteroFLFedAvg(ScaleFLFedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.pruning_mode = ["scale"] * self.no_of_exits
        self._snip_any = False
        self._central_snip_enabled = False
        self._snip_masks_by_exit = {i: {} for i in range(self.no_of_exits)}

        logger.info(f"[HeteroFL] Initialized with {self.no_of_exits} exits, pure width scaling mode")

    def configure_fit(self, rnd: int, parameters: Parameters, client_manager):
        base = super().configure_fit(rnd, parameters, client_manager)
        if not base:
            return base

        patched = []
        for client, fitins in base:
            exit_i = self.clients_exit.get(client.cid, 0)

            c = dict(fitins.config or {})

            c.pop("snip_mask", None)

            c["send_full_local_state"] = True
            c["keyset_kind"] = "full"

            fitins.config = c
            patched.append((client, fitins))

            logger.debug(
                f"[HeteroFL][cfg][rnd {rnd}] cid={client.cid} exit={exit_i} "
                f"width_scale={float(self.width_scaling[exit_i]):.3f}"
            )

        logger.info(f"[HeteroFL][rnd {rnd}] Width-scaling with full state aggregation (no SNIP).")
        return patched

    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
        current_parameters: Parameters = None,
        server=None,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        return super().aggregate_fit(rnd, results, failures, current_parameters, server)
