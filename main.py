import sys
from pprint import pformat
from config import get_args
from pathlib import Path
from src.data import prepare_fl_partitioned_dataset
from src.apps import get_app
from src.server import get_server
from src.simulation import start_simulation
from src.log import Checkpoint

import numpy as np
import random
import torch

import logging
logger = logging.getLogger(__name__)

def main():
    config = get_args()
    ckp = Checkpoint(config)

    logger.info(f'Command ran: {" ".join(sys.argv)}')
    logger.info(pformat(config))
    if config['run']:
        ckp.init_wandb()
        logger.info(f'Run ID: {ckp.config.run_id}')

        if hasattr(ckp.config, 'seed'):
            logger.info(f'Setting fixed seed: {ckp.config.seed}')
            torch.manual_seed(ckp.config.seed)
            random.seed(ckp.config.seed)
            np.random.seed(ckp.config.seed)

        import os as _os
        if _os.environ.get("SNOWFL_DETERMINISTIC", "") == "1":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            except Exception:
                pass
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception as _e:
                logger.warning(f"[DETERMINISTIC] use_deterministic_algorithms unavailable: {_e}")
            logger.info("[DETERMINISTIC-FP32] cudnn.deterministic=True benchmark=False TF32=off "
                        "use_deterministic_algorithms(warn_only) - forcing identical numerics across GPUs")

        torch.set_num_threads(ckp.config.cpu_threads)

        prepare_fl_partitioned_dataset(ckp)

        my_app = get_app(ckp)

        server = get_server(ckp, strategy_fns=my_app.get_strategy_fns())

        start_simulation(ckp, server=server, app=my_app)

        ckp.update_wandb_config()

if __name__ == "__main__":
    main()
