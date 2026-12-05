from abc import ABC, abstractmethod
from src.log import Checkpoint
from flwr.server.server import Server
from src.utils import get_func_from_config

class App(ABC):
    def __init__(self, ckp:Checkpoint, *args, **kwargs):
        self.ckp = ckp
        self.app_config = ckp.config.app

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_bound_strategy", None)
        return state

    def get_client_fn(self):
        client = get_func_from_config(self.app_config.client)
        def client_fn(cid: str):
            return client(
                cid,
                self.ckp,
                **self.app_config.client.args
            )

        return client_fn

    def get_strategy_fns(self):
        return {
            'on_fit_config_fn': self.get_fit_config_fn(),
            'on_evaluate_config_fn': self.get_evaluate_config_fn(),
            'eval_fn': self.get_eval_fn()
        }

    @abstractmethod
    def get_fit_config_fn(self):
        pass

    @abstractmethod
    def get_evaluate_config_fn(self):
        pass

    @abstractmethod
    def get_eval_fn(self):
        pass

    @abstractmethod
    def run(self,
        server: Server):
        raise NotImplementedError
