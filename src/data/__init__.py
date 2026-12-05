from .utils import *
from src.utils import get_func_from_config
from .cifar10_dataset import Cifar10Dataset
from .cifar100_dataset import Cifar100Dataset
from .femnist_dataset import FemnistDataset
from .shakespeare_dataset import ShakespeareDataset
for _opt_name, _opt_mod, _opt_cls in [
    ("Cifar10CDataset", ".cifar10C_dataset", "Cifar10CDataset"),
    ("OfficeDataset", ".office_dataset", "OfficeDataset"),
    ("DomainNetDataset", ".domainnet_dataset", "DomainNetDataset"),
    ("CommandsDataset", ".commands_dataset", "CommandsDataset"),
    ("TinyImagenetDataset", ".tiny_imagenet_dataset", "TinyImagenetDataset"),
]:
    try:
        _m = __import__(f"src.data{_opt_mod}", fromlist=[_opt_cls])
        globals()[_opt_name] = getattr(_m, _opt_cls)
    except Exception as _opt_err:
        globals()[_opt_name] = None

def prepare_fl_partitioned_dataset(ckp):
    data_config = ckp.config.data
    data_class = get_func_from_config(data_config)

    dataset = data_class(ckp, **data_config.args)
    if not dataset.pre_partition:
        dataset.create_fl_partitions()
