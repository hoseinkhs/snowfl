import numpy as np
import copy
from flwr.server.strategy import FedAvg as FlowerFedAvg
from flwr.server.client_manager import ClientManager
from src.utils import get_func_from_config
from typing import Dict, Optional, Tuple, List, Any
from flwr.server.client_proxy import ClientProxy
from collections import defaultdict
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    Parameters,
    Weights,
    Scalar,
    FitRes,
    FitIns,
    parameters_to_weights,
    weights_to_parameters,
)

import logging
logger = logging.getLogger(__name__)

class EarlyExitFedAvg(FlowerFedAvg):
    def __init__(self, ckp, client_valuation=None, *args, **kwargs):
        for _k in (
            'runtime_owen_schedule', 'owen_agg_warmup',
            'bn_bootstrap', 'bn_sync_every', 'bn_on_regroup',
            'bn_calib_source', 'bn_calib_batches',
            'per_exit_floor_scale', 'owen_clip_floor', 'owen_clip_ceil',
            'owen_value_amplify',
        ):
            kwargs.pop(_k, None)
        super().__init__(*args, **kwargs)
        self.ckp = ckp
        self.config = ckp.config
        self.net_config = self.config.models.net
        arch_fn = get_func_from_config(self.net_config)

        global_net_args = copy.deepcopy(self.net_config.args)
        if 'depth' in global_net_args:
            del global_net_args['depth']
        if 'width_scale' in global_net_args:
            del global_net_args['width_scale']
        global_net = arch_fn(device='cpu', **global_net_args)

        self.global_sd_keys = global_net.trainable_state_dict_keys
        self.global_sd_shapes = {k: tuple(v.shape) for k, v in global_net.state_dict().items()}
        self.blks_to_exit = global_net.blks_to_exit
        self.no_of_exits = len(global_net.exit_heads)
        no_of_clients = self.config.simulation.num_clients

        self.exit_local_sd_keys = {}
        for exit_i in range(self.no_of_exits):
            net_args = copy.deepcopy(self.net_config.args)
            blk_to_exit = self.blks_to_exit[exit_i]
            net_args['depth'] = blk_to_exit + 1
            if 'ee_layer_locations' in net_args:
                net_args['ee_layer_locations'] = net_args['ee_layer_locations'][:exit_i + 1]

            local_net = arch_fn(device='cpu', **net_args)
            self.exit_local_sd_keys[exit_i] = local_net.trainable_state_dict_keys

        self.clients_exit = {}
        for i in range(no_of_clients):
            if self.config.app.args.mode == 'maximum':
                max_exit = self.no_of_exits - 1
            else:
                max_exit = i % self.no_of_exits
            self.clients_exit[str(i)] = max_exit

    def configure_fit(self, rnd: int, parameters: Parameters, client_manager: ClientManager) -> List[Tuple[ClientProxy, FitIns]]:
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(rnd)

        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)

        client_instructions = []
        global_sd = dict(zip(self.global_sd_keys, parameters_to_weights(parameters)))

        for client in clients:
            exit_i = self.clients_exit[client.cid]
            local_sd_keys = self.exit_local_sd_keys[exit_i]

            local_weights = [global_sd[k] for k in local_sd_keys]

            assert len(local_weights) == len(local_sd_keys)

            client_instructions.append((client, FitIns(weights_to_parameters(local_weights), config)))
        return client_instructions

    def aggregate_fit(self, rnd: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[BaseException], current_parameters: Parameters, server=None) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results: return None, {}
        if not self.accept_failures and failures: return None, {}

        global_sd = dict(zip(self.global_sd_keys, parameters_to_weights(current_parameters)))
        agg_updates = {key: np.zeros_like(val, dtype=np.float32) for key, val in global_sd.items()}
        agg_counts = {key: np.zeros_like(val, dtype=np.float32) for key, val in global_sd.items()}

        for client, fit_res in results:
            exit_i = self.clients_exit[client.cid]
            local_keys = self.exit_local_sd_keys[exit_i]
            client_weights = parameters_to_weights(fit_res.parameters)
            weight = fit_res.num_examples

            for i, key in enumerate(local_keys):
                sl = tuple(slice(0, s) for s in client_weights[i].shape)
                agg_updates[key][sl] += weight * client_weights[i]
                agg_counts[key][sl] += weight

        new_global_sd = {}
        for key, old_val in global_sd.items():
            mask = agg_counts[key] > 0
            new_val = np.copy(old_val)
            new_val[mask] = agg_updates[key][mask] / agg_counts[key][mask]
            new_global_sd[key] = new_val

        return weights_to_parameters(list(new_global_sd.values())), {}

    def evaluate(self, parameters: Parameters, partition: str = 'test') -> Optional[Tuple[float, Dict[str, Scalar]]]:
        if self.eval_fn is None: return None

        global_sd = dict(zip(self.global_sd_keys, parameters_to_weights(parameters)))

        all_metrics = defaultdict(list)
        total_loss = 0.0

        for exit_i in range(self.no_of_exits):
            local_keys = self.exit_local_sd_keys[exit_i]
            local_weights = [global_sd[k] for k in local_keys if k in global_sd]

            loss, metrics = self.eval_fn(local_weights, partition, exit_i, self.blks_to_exit[exit_i])
            total_loss += loss
            for k, v in metrics.items():
                all_metrics[k].append(v)

        if __import__("os").environ.get("SNOWFL_EVAL_VALID", "0") == "1":
            all_metrics = {k: v for k, v in all_metrics.items()
                           if all(isinstance(x, (int, float, np.integer, np.floating)) for x in v)}
        final_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
        avg_loss = total_loss / self.no_of_exits if self.no_of_exits > 0 else 0

        return avg_loss, final_metrics
