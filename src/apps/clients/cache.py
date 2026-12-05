from copy import deepcopy
from typing import Callable, Any, Tuple, Dict

_SUBNET_CACHE: Dict[Tuple[Any, ...], "torch.nn.Module"] = {}

def get_or_build(key: Tuple[Any, ...], builder_fn: Callable[[], "torch.nn.Module"]):
    if key not in _SUBNET_CACHE:
        _SUBNET_CACHE[key] = builder_fn().cpu()
    return deepcopy(_SUBNET_CACHE[key])
