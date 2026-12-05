import argparse
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
RAPL_MAX = "/sys/class/powercap/intel-rapl:0/max_energy_range_uj"


def read_energy():
    try:
        with open(RAPL) as f:
            return int(f.read())
    except Exception:
        return None


def joules(a, b):
    if a is None or b is None:
        return None
    d = b - a
    if d < 0:
        try:
            with open(RAPL_MAX) as f:
                d += int(f.read())
        except Exception:
            return None
    return d / 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clients", type=int, default=100)
    p.add_argument("--cohort", type=int, default=10)
    p.add_argument("--tiers", type=int, default=4)
    p.add_argument("--perms", type=int, default=32)
    p.add_argument("--dim", type=int, default=2030000)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--out", default="")
    a = p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.path.insert(0, ROOT)
    import torch
    from src.server.strategies.valuations.owen_value import OwenMC
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    n, k, g, d = a.clients, a.cohort, a.tiers, a.dim
    store = torch.randn(n, d)
    fresh = torch.randn(k, d)
    weights = torch.rand(k)
    tier = torch.arange(n) % g
    target = torch.randn(d)
    me = types.SimpleNamespace(n_perm=a.perms, projection_power=0.5, magnitude_power=1.0, additive_utility=False,
                               use_target_in_shapley=True, jitter=1e-6, similarity="cosine")
    me.coalition_utility_grouprep = lambda coal, rep, t, lam: OwenMC.coalition_utility_grouprep(me, coal, rep, t, lam)

    def one_round():
        _ = (fresh * (weights / weights.sum())[:, None]).sum(0)
        store[:k] = fresh
        rep = {j: store[tier == j].sum(0) for j in range(g)}
        OwenMC._group_shapley_from_rep(me, rep, target, lam=0.1, seed=0)
        for j in range(g):
            x = store[tier == j]
            xn = x / (x.norm(dim=1, keepdim=True) + 1e-12)
            _ = xn @ xn.T
            _ = xn @ target

    one_round()
    e0, t0 = read_energy(), time.perf_counter()
    for _ in range(a.rounds):
        one_round()
    seconds = (time.perf_counter() - t0) / a.rounds
    energy = joules(e0, read_energy())
    energy = None if energy is None else energy / a.rounds
    res = dict(clients=n, cohort=k, tiers=g, perms=a.perms, dim=d, round_s=seconds, round_j=energy,
               stored_gb=n * d * 4 / 2**30)
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
