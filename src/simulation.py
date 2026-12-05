import ray
import torch
from typing import Optional
from src.log import Checkpoint
from src.apps import App

from flwr.server.server import Server
from flwr.server.client_manager import ClientManager
from flwr.simulation.ray_transport.ray_client_proxy import RayClientProxy

import logging
logger = logging.getLogger(__name__)

def parse_ray_resources(cpus: int, vram: int):
    gpu_ratio = 0.0
    if torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(0).total_memory

        total_vram = float(total_vram)/(1024**2)

        total_vram -= 1024

        gpu_ratio = float(vram)/total_vram
        logger.info(f"GPU percentage per client: {100*gpu_ratio:.2f} % ({vram}/{total_vram})")

    else:
        logger.warn("No CUDA device found. Disabling GPU usage for Flower clients.")

    return {'num_cpus': cpus, 'num_gpus': gpu_ratio}

def parse_ray_resources_2(cpus: int, gpus: float):
    return {"num_cpus": cpus, "num_gpus": gpus}

def start_simulation(
    ckp: Checkpoint,
    server: Server,
    app: App,
) -> None:
    sim_config = ckp.config.simulation

    max_concurrent = sim_config.get("max_concurrent_clients", 2)
    import os as _os_ray, json as _json_ray
    _ria = dict(sim_config.ray_init_args)
    try:
        _objgb = float(_os_ray.environ.get("SNOWFL_RAY_OBJSTORE_GB", "0") or 0)
    except Exception:
        _objgb = 0.0
    if _objgb > 0 and "object_store_memory" not in _ria:
        _ria["object_store_memory"] = int(_objgb * (1024 ** 3))
        _spill = _os_ray.environ.get("SNOWFL_RAY_SPILL_DIR") or (
            (_os_ray.environ.get("SLURM_TMPDIR") or "/tmp") + "/ray_spill")
        try:
            _os_ray.makedirs(_spill, exist_ok=True)
        except Exception:
            _spill = "/tmp/ray_spill"
            try:
                _os_ray.makedirs(_spill, exist_ok=True)
            except Exception:
                pass
        _sc = dict(_ria.get("_system_config", {}) or {})
        _sc.setdefault("object_spilling_config", _json_ray.dumps(
            {"type": "filesystem", "params": {"directory_path": _spill}}))
        _sc.setdefault("automatic_object_spilling_enabled", True)
        _ria["_system_config"] = _sc
        logger.info(f"[RAY-OOM-GUARD] object_store_memory={_objgb}GB spill_dir={_spill}")
    try:
        ray.init(**_ria)
    except Exception as _ray_err:
        logger.warning(f"[RAY-OOM-GUARD] ray.init(**guarded) failed ({_ray_err}); retrying without _system_config")
        _ria.pop("_system_config", None)
        try:
            ray.init(**_ria)
        except Exception as _ray_err2:
            logger.warning(f"[RAY-OOM-GUARD] cap-only ray.init failed ({_ray_err2}); using upstream args")
            ray.init(**sim_config.ray_init_args)
    gpus_per_client = sim_config.ray_init_args.get("num_gpus", 1) / max_concurrent
    resources = parse_ray_resources_2(sim_config.client_resources.get("num_gpus", 1), gpus_per_client)
    for i in range(sim_config.num_clients):
        temp_client = app.get_client_fn()(str(i))
        print(f"[REGISTER] CID={i}, lid={temp_client.lid}")

        client_proxy = RayClientProxy(
            client_fn=app.get_client_fn(),
            cid=str(i),
            resources=resources,
        )
        client_proxy.lid = getattr(temp_client, "lid", 0)
        client_proxy.value = 1 / sim_config.num_clients
        server.client_manager().register(client=client_proxy)


    app.run(server)

    server.disconnect_all_clients()
