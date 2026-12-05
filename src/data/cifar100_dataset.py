import os
from pathlib import Path
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .fl_dataset import FederatedDataset
from .utils import VisionDataset_FL

logger = logging.getLogger(__name__)

def cifar100Transformation(augment):
    mean = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
    std  = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)

    if augment == "jit":
        return transforms.Compose([
            transforms.ToTensor(),
        ])
    elif augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

class Cifar100Dataset(FederatedDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.data_dir = self.path_to_data
        self.path_to_data = Path(os.path.join(self.path_to_data, "cifar-100-python"))

        self.jit_augment = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize(
                (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
            ),
        ])

        self.jit_normalize = transforms.Compose([
            transforms.Normalize(
                (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
            ),
        ])

    def download(self):
        if not os.path.exists(self.path_to_data):
            logger.info("Generating unified CIFAR-100 dataset")
            self.path_to_data.mkdir(parents=True, exist_ok=True)

            test_path = self.path_to_data / "test.pt"
            test_data = datasets.CIFAR100(root=self.data_dir, train=False, download=True)
            X_test, y_test = test_data.data, np.array(test_data.targets, dtype=np.int64)
            torch.save([X_test, y_test], test_path)

            train_path = self.path_to_data / "train.pt"
            train_data = datasets.CIFAR100(root=self.data_dir, train=True, download=True)
            X_train, y_train = train_data.data, np.array(train_data.targets, dtype=np.int64)
            torch.save([X_train, y_train], train_path)

    def get_dataloader(
        self,
        data_pool,
        partition,
        batch_size,
        num_workers,
        augment,
        cid=None,
        path=None,
        shuffle=False,
        val_ratio=0.0,
        seed=None,
        **kwargs,
    ):
        data_pool = data_pool.lower()
        assert data_pool in ("server", "train", "test"), "Data pool must be in server, train, or test"

        if path is not None and os.path.exists(path):
            prefix_path = path if cid is None else os.path.join(path, cid)
            path = os.path.join(prefix_path, f"{partition}.pt")
        else:
            if data_pool == "server":
                assert cid is None
                path = os.path.join(self.dataset_fl_root, f"{partition}.pt")
            elif data_pool == "train":
                prefix_path = self.fed_train_dir if cid is None else os.path.join(self.fed_train_dir, cid)
                path = os.path.join(prefix_path, f"{partition}.pt")
            else:
                prefix_path = self.fed_test_dir if cid is None else os.path.join(self.fed_test_dir, cid)
                path = os.path.join(prefix_path, f"{partition}.pt")

        transform = cifar100Transformation(augment)

        if val_ratio:
            assert partition.lower() == "train", "Validation split only supported from the training partition"
            assert seed is not None, "Provide a 'seed' for deterministic val split"

            dataset = VisionDataset_FL(path_to_data=path, transform=transform)

            val_len = int(val_ratio * len(dataset))
            train_len = len(dataset) - val_len
            splits = torch.utils.data.random_split(
                dataset, [train_len, val_len], generator=torch.Generator().manual_seed(seed)
            )

            return [
                DataLoader(
                    ds,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    pin_memory=True,
                    drop_last=False,
                    shuffle=shuffle,
                    **kwargs,
                )
                for ds in splits
            ]
        else:
            dataset = VisionDataset_FL(path_to_data=path, transform=transform)
            return DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
                shuffle=shuffle,
                **kwargs,
            )
