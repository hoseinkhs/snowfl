import os
import sys
import wandb
import yaml
import copy
import pickle
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from datetime import datetime
from config import AttrDict
from filelock import FileLock, Timeout
from pathlib import Path
from collections import defaultdict


import logging
logger = logging.getLogger(__name__)


class StreamToLogger:
    def __init__(self, logger, level=logging.INFO, fallback_stream=None):
        self.logger = logger
        self.level = level
        self._buf = ""
        self.fallback_stream = fallback_stream

    def write(self, message):
        if not message:
            return
        self._buf += message
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip()
            if line:
                self.logger.log(self.level, line)

    def flush(self):
        if self._buf.strip():
            self.logger.log(self.level, self._buf.strip())
        self._buf = ""

    def fileno(self):
        if self.fallback_stream is not None and hasattr(self.fallback_stream, "fileno"):
            return self.fallback_stream.fileno()
        return 2

    def isatty(self):
        if self.fallback_stream is not None and hasattr(self.fallback_stream, "isatty"):
            return self.fallback_stream.isatty()
        return False

class Checkpoint():
    def __init__(self, args=None):
        if args is None:
            args = {}
        if not isinstance(args, dict):
            args = dict(args)

        if 'name' not in args:
            args['name'] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.name = args['name']
        self._config = None

        if 'run_id' not in args:
            args['run_id'] = wandb.util.generate_id()

        self.init_logger(args.get('debug', False), args['app']['args']['save_log_file'].replace('.pkl', ''))
        self.args = args

    @property
    def config(self):
        if self._config is None:
            logger.warn('wandb config has not been initialized. Call Checkpoint.init_wandb()')
        return self._config

    def update_wandb_config(self):
        wandb.config.update(self._config, allow_val_change=True)

    def init_wandb(self):
        program_args = copy.deepcopy(self.args)
        dont_save = ['debug', 'run']
        for a in dont_save:
            program_args.pop(a, None)

        wandb_args = self.args['wandb_args']

        os.environ["WANDB_SILENT"] = "false"
        wandb.init(
            id=self.args['run_id'],
            name=self.name,
            config=program_args,
            resume='allow',
            **wandb_args
        )
        if 'mode' in wandb_args and wandb_args['mode'] == 'disabled':
            import random
            import string
            _pinned = os.environ.get('SNOWFL_RUN_DIR')
            if _pinned:
                wandb.run.dir = _pinned
                os.makedirs(wandb.run.dir, exist_ok=True)
            else:
                wandb.run.dir = './wandb/' + ''.join(random.choices(string.ascii_uppercase + string.digits, k=24))
                os.makedirs(wandb.run.dir)
        os.environ["WANDB_SILENT"] = "true"
        self._config = AttrDict(wandb.config)
        self.run_dir = wandb.run.dir

        if not os.path.exists(os.path.join(self.run_dir, 'user_config.yaml')):
            with open(os.path.join(self.run_dir, 'user_config.yaml'), 'w') as f:
                logger.info(f"Saving user\'s config to {self.run_dir}")
                yaml.dump(program_args, f)

        if self.args['save_run_id']:
            os.makedirs(self.args['save_id_path'], exist_ok=True)
            pkl_path = os.path.join(self.args['save_id_path'], 'run_ids.pkl')
            d = {}
            if os.path.exists(pkl_path):
                lock = FileLock("{}.lock".format(pkl_path))
                try:
                    with lock.acquire(timeout = 10):
                        with open(pkl_path, 'rb') as handle:
                            d = pickle.load(handle)
                except Timeout:
                    logger.error('Lock not acquired to read pickle file for run_ids.')
            if self.name in d:
                d[self.name].append(self.args['run_id'])
            else:
                d[self.name] = [self.args['run_id']]
            lock = FileLock("{}.lock".format(pkl_path))
            try:
                with lock.acquire(timeout = 10):
                    self._atomic_pickle_dump(d, pkl_path)
            except Timeout:
                logger.error('Lock not acquired to update pickle file for run_ids.')


    def init_logger(self, debug=False, base_dir=None):
        level = logging.DEBUG if debug else logging.INFO
        handlers = [logging.StreamHandler(sys.stdout)]

        if not base_dir:
            base_dir = getattr(self, "run_dir", None) or "./logs"
        os.makedirs(base_dir, exist_ok=True)
        log_path = os.path.join(base_dir, "train.log")

        handlers.append(logging.FileHandler(log_path, mode="a", encoding="utf-8"))

        logging.basicConfig(
            level=level,
            handlers=handlers,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            force=True,
        )

        logger.info(f"[LOG] Writing to: {os.path.abspath(log_path)}")
        sys.stdout = StreamToLogger(logging.getLogger("STDOUT"), logging.INFO)
        sys.stderr = StreamToLogger(logging.getLogger("STDERR"), logging.ERROR)

    def log(self, *args, **kwargs):
        wandb.log(*args, **kwargs)

    def log_summary(self, k, v):
        wandb.run.summary[k] = v

    def plot(self, title, x, y, plt_type='plot', ylabel='Weight', xlabel='Loss', figsize=(20, 5), dpi=80):
        figure(figsize=figsize, dpi=dpi)
        getattr(plt, plt_type)(x,y)
        plt.ylabel(ylabel)
        plt.xlabel(xlabel)
        plt.title(title)
        plt.savefig(os.path.join(self.run_dir, f'{title}.png'))
        plt.clf()

    def get_weights_distributions(self, model):
        w_hists = {}
        bins = 256
        for name, param in model.named_parameters():
            if len(param.shape) == 4:
                if param.shape[2] == 3 and param.shape[3] == 3:
                    w_hists[name] = wandb.Histogram(param.detach().cpu(),
                                                    num_bins=bins)

        return w_hists

    @staticmethod
    def _atomic_pickle_dump(value, dest_path):
        tmp_path = dest_path + '.tmp'
        with open(tmp_path, 'wb') as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
        logger.info(f'[atomic-ckpt] wrote {dest_path} (tmp+fsync+replace)')

    def save(self, filepath, value, sync_to_cloud=True):
        if os.path.dirname(filepath):
            os.makedirs(os.path.join(self.run_dir, os.path.dirname(filepath)), exist_ok=True)

        self._atomic_pickle_dump(value, os.path.join(self.run_dir, filepath))

        policy = 'live' if sync_to_cloud else 'end'
        wandb.save(filepath, policy=policy)

    def offline_save(self, filepath, value):
        if os.path.dirname(filepath):
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

        self._atomic_pickle_dump(value, filepath)

    def load(self, filepath):
        try:
            filepath = wandb.restore(filepath).name
        except (ValueError, AttributeError):
            logger.info(f'Trying to restore {filepath} but not found. Trying local path..')
            return self.offline_load(os.path.join(self.run_dir, filepath))

        with open(filepath, 'rb') as f:
            return pickle.load(f)

    def offline_load(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                try:
                    return pickle.load(f)
                except EOFError:
                    logger.info(f'{filepath} is likely corrupted.')
                    return None
        else:
            logger.info(f'{filepath} not found.')
            return None

    def load_model_from_run_id(self, wandb_run_path,
        save_as='latest_weights.pkl'):
        parameters = None
        pretrain_path = f'{self.run_dir}/pretrained_model'
        pretrain_local_path = os.path.join(pretrain_path, save_as)

        if not os.path.exists(pretrain_local_path):
            api = wandb.Api()
            split_path = Path(wandb_run_path).parts
            assert len(split_path) >= 3, 'invalid wandb run path'
            wandb_run = os.path.join(*split_path[:3])
            wandb_folder = split_path[3:]

            if not wandb_folder:
                wandb_folder = 'models/latest_weights.pkl'
            else:
                wandb_folder = os.path.join(*wandb_folder)

            try:
                run = api.run(wandb_run)
            except:
                logger.error(f'{wandb_run} not found')
            if run.state == 'crashed' or run.state == 'failed':
                logger.error(f'{wandb_run} crashed/failed')

            run.file(wandb_folder).download(replace=False, root=pretrain_path)
            os.rename(os.path.join(pretrain_path, wandb_folder), os.path.join(pretrain_path, save_as))
            try:
                wandb.save(f'pretrained_model/{save_as}')
            except:
                logger.warning(f'wandb has not been initialized. cannot sync pretrain model.')
        with open(pretrain_local_path, 'rb') as f:
            parameters = pickle.load(f)
        return parameters

    def save_results_logfile(self, group_name, alpha, k, v, filepath='results.pkl', ps_type='default', reset=False, round_idx=None):
        if not os.path.exists(filepath):
            logger.info(f'Results {filepath} not found! Creating new..')
            all_results = defaultdict(dict)

        logger.info(f'Saving {k}={v} to logfile: {filepath}')
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        lock = FileLock("{}.lock".format(filepath))
        try:
            with lock.acquire(timeout = 60):
                if os.path.exists(filepath):
                    with open(filepath, 'rb') as handle:
                        all_results = pickle.load(handle)

                if group_name not in all_results:
                    all_results[group_name] = defaultdict(dict)
                if alpha not in all_results[group_name]:
                    all_results[group_name][alpha] = defaultdict(dict)
                if ps_type not in all_results[group_name][alpha]:
                    all_results[group_name][alpha][ps_type] = defaultdict(list)

                if reset:
                    all_results[group_name][alpha][ps_type][k] = [v]
                else:
                    if round_idx is not None:
                        _ps = all_results[group_name][alpha][ps_type]
                        _rmap = _ps.get('_rounds')
                        if not isinstance(_rmap, dict):
                            _rmap = {}
                            _ps['_rounds'] = _rmap
                        _rl = _rmap.setdefault(k + "::r", [])
                        _vl = _ps[k]
                        while len(_rl) < len(_vl):
                            _rl.append(None)
                        if round_idx in _rl:
                            _vl[_rl.index(round_idx)] = v
                        else:
                            _vl.append(v)
                            _rl.append(round_idx)
                    else:
                        all_results[group_name][alpha][ps_type][k].append(v)

                self._atomic_pickle_dump(all_results, filepath)

        except Timeout:
            logger.error('Lock not acquired to read pickle file.')
