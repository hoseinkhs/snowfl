import hashlib
import os

import numpy as np
import torch

_HELD = {}


def holdout_enabled(args=None):
    if os.environ.get("SNOWFL_HOLDOUT_SERVER_VAL", "0") == "1":
        return True
    try:
        v = getattr(args, "holdout_server_val", False)
    except Exception:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def _numpy(a):
    return a.numpy() if torch.is_tensor(a) else np.asarray(a)


def _keys(x, y, x_dtype, y_dtype):
    n = x.shape[0]
    if n == 0:
        return []
    fx = np.ascontiguousarray(x.astype(x_dtype, copy=False).reshape(n, -1))
    fy = np.ascontiguousarray(y.astype(y_dtype, copy=False).reshape(n, -1))
    return [hashlib.blake2b(fx[i].tobytes() + fy[i].tobytes(), digest_size=16).digest() for i in range(n)]


def server_val_keys(val_pt):
    stamp = (val_pt, os.path.getmtime(val_pt))
    if stamp not in _HELD:
        x, y = torch.load(val_pt)
        x, y = _numpy(x), _numpy(y)
        _HELD.clear()
        _HELD[stamp] = (set(_keys(x, y, x.dtype, y.dtype)), x.dtype, y.dtype)
    return _HELD[stamp]


def rows_outside_server_val(x, y, val_pt):
    if not os.path.exists(val_pt):
        return None
    held, x_dtype, y_dtype = server_val_keys(val_pt)
    keys = _keys(_numpy(x), _numpy(y), x_dtype, y_dtype)
    return np.flatnonzero(np.array([k not in held for k in keys], dtype=bool))


def take_rows(a, idx):
    if torch.is_tensor(a):
        return a[torch.as_tensor(idx, dtype=torch.long)]
    return np.asarray(a)[idx]
