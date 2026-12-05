import argparse
import contextlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
RAPL_MAX = "/sys/class/powercap/intel-rapl:0/max_energy_range_uj"
STAGE_BLOCKS = [18, 18, 18]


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


def masks_from_counts(spec):
    sw, mids, depth = spec["stage_widths"], spec["mids"], spec["net_args"]["depth"]
    masks = {"conv1": list(range(sw[0]))}
    i = 0
    for s, nb in enumerate(STAGE_BLOCKS):
        take = min(nb, depth - sum(STAGE_BLOCKS[:s]))
        for b in range(max(0, take)):
            masks[f"layers.{s}.{b}.conv1"] = list(range(mids[i]))
            masks[f"layers.{s}.{b}.conv2"] = list(range(sw[s]))
            if b == 0 and s > 0:
                masks[f"layers.{s}.0.downsample.0"] = list(range(sw[s]))
            i += 1
    return masks


def build(spec):
    import torch
    from src.models.model_utils import disable_bn_tracking, retarget_exit_preconv_bns
    from src.models.resnet_exit_template import exit_resnet_template
    from src.models.snip_utils import hard_prune_resnet
    torch.manual_seed(0)
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        if spec["kind"] == "snip":
            base = exit_resnet_template(device="cpu", **spec["net_args"])
            model = hard_prune_resnet(base, masks_from_counts(spec), patch_sample=None, patch_loader=None,
                                      skip_deepcopy=True, width_scale=spec["width"])
            retarget_exit_preconv_bns(model)
        else:
            model = exit_resnet_template(device="cpu", **spec["net_args"])
            disable_bn_tracking(model)
    return model.train()


def child(spec, a):
    sys.path.insert(0, ROOT)
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(a["threads"])
    classes = int(spec.get("num_classes", 10))
    xb = torch.randn(a["bench_batch"], 3, 32, 32)
    yb = torch.randint(0, classes, (a["bench_batch"],))
    model = build(spec)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    def step(x, y):
        opt.zero_grad()
        out = model(x)
        outs = [o for o in (out if isinstance(out, (list, tuple)) else [out]) if o is not None]
        sum(F.cross_entropy(o, y) for o in outs).backward()
        opt.step()

    params = sum(p.numel() for p in model.parameters())
    if a["mode"] == "bench":
        times = []
        for i in range(a["warmup"] + a["bench_steps"]):
            t0 = time.perf_counter()
            opt.zero_grad()
            out = model(xb)
            logits = out[-1] if isinstance(out, (list, tuple)) else out
            F.cross_entropy(logits, yb).backward()
            opt.step()
            if i >= a["warmup"]:
                times.append(time.perf_counter() - t0)
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print("RES " + json.dumps(dict(params=params, step_ms=1000 * statistics.median(times), peak_mb=peak_mb)))
        return
    n, bs = a["samples"], a["batch"]
    x = torch.randn(n, 3, 32, 32)
    y = torch.randint(0, classes, (n,))
    for _ in range(a["warmup"]):
        step(x[:bs], y[:bs])
    e0, t0, steps = read_energy(), time.perf_counter(), 0
    for _ in range(a["epochs"]):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            step(x[idx], y[idx])
            steps += 1
    round_s = time.perf_counter() - t0
    round_j = joules(e0, read_energy())
    print("RES " + json.dumps(dict(params=params, round_s=round_s, round_j=round_j, steps=steps)))


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specs", default=os.path.join(HERE, "tier_specs_cifar10.json"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--bench_batch", type=int, default=32)
    p.add_argument("--bench_steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=475)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", default="")
    p.add_argument("--child", default="")
    p.add_argument("--mode", default="bench")
    a = vars(p.parse_args())
    if a["child"]:
        child(json.loads(a["child"]), a)
        return
    with open(a["specs"]) as f:
        specs = json.load(f)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(a["threads"]), MKL_NUM_THREADS=str(a["threads"]))
    passed = []
    for k in ("threads", "bench_batch", "bench_steps", "warmup", "samples", "batch", "epochs"):
        passed += [f"--{k}", str(a[k])]
    rows = []
    print(f"{'method':8s} {'tier':>4s} {'params':>9s} {'step ms':>8s} {'peak MB':>8s} {'round s':>8s} {'round J':>8s}")
    for spec in specs:
        reps = []
        for _ in range(a["reps"]):
            res = {}
            for mode in ("bench", "round"):
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", json.dumps(spec), "--mode", mode] + passed,
                                   cwd=ROOT, env=env, capture_output=True, text=True)
                line = [l for l in r.stdout.splitlines() if l.startswith("RES ")]
                if r.returncode != 0 or not line:
                    sys.exit(r.stderr[-2000:])
                res.update(json.loads(line[-1][4:]))
            reps.append(res)
        row = dict(method=spec["method"], tier=spec["tier"], params=reps[0]["params"], steps=reps[0]["steps"])
        for k in ("step_ms", "peak_mb", "round_s", "round_j"):
            row[k] = median([r[k] for r in reps])
        rows.append(row)
        energy = "n/a" if row["round_j"] is None else f"{row['round_j']:.0f}"
        print(f"{row['method']:8s} {row['tier']:4d} {row['params']:9d} {row['step_ms']:8.1f} {row['peak_mb']:8.0f} "
              f"{row['round_s']:8.2f} {energy:>8s}", flush=True)
    if a["out"]:
        with open(a["out"], "w") as f:
            json.dump(dict(settings={k: a[k] for k in a if k not in ("child", "out", "specs")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
