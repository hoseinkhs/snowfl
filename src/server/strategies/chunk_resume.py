import copy
import logging
import os

import torch
from flwr.common import parameters_to_weights, weights_to_parameters

logger = logging.getLogger(__name__)


def snapshot(strategy, attrs):
    return {a: copy.deepcopy(getattr(strategy, a)) for a in attrs if hasattr(strategy, a)}


def save_strategy_checkpoint(strategy, rnd, params, state):
    cdir = getattr(strategy, "checkpoint_dir", "") or ""
    if not cdir:
        return False
    every = int(getattr(strategy, "checkpoint_every", 1) or 1)
    if int(rnd) % every != 0:
        return False
    os.makedirs(cdir, exist_ok=True)
    latest = os.path.join(cdir, "latest.pt")
    tmp = latest + ".tmp"
    torch.save({"rnd": int(rnd), "parameters": parameters_to_weights(params), "state": state}, tmp)
    os.replace(tmp, latest)
    return True


def load_strategy_checkpoint(strategy):
    if getattr(strategy, "_checkpoint_loaded", False):
        return None
    path = getattr(strategy, "load_checkpoint_path", "") or ""
    if not path or not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu")
    strategy._checkpoint_loaded = True
    return int(ck["rnd"]), weights_to_parameters(list(ck["parameters"])), dict(ck.get("state") or {})
