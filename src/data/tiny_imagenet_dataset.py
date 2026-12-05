from __future__ import annotations

import os
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from .fl_dataset import FederatedDataset
from .utils import VisionDataset_FL

logger = logging.getLogger(__name__)

TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"

_TIN_MEAN = (0.4802, 0.4481, 0.3975)
_TIN_STD  = (0.2770, 0.2691, 0.2821)


def tinyImagenetTransformation(augment):
    S = int(os.environ.get("SNOWFL_IMG_SIZE", "64"))
    pre = [transforms.Resize((S, S))] if S != 64 else []
    crop64 = [] if S != 64 else [transforms.RandomCrop(64, padding=8)]
    if augment == "jit":
        return transforms.Compose(pre + [transforms.ToTensor()])
    elif augment == "strong":
        return transforms.Compose(pre + crop64 + [
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            transforms.ToTensor(),
            transforms.Normalize(_TIN_MEAN, _TIN_STD),
            transforms.RandomErasing(p=0.25),
        ])
    elif augment:
        return transforms.Compose(pre + crop64 + [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_TIN_MEAN, _TIN_STD),
        ])
    else:
        return transforms.Compose(pre + [
            transforms.ToTensor(),
            transforms.Normalize(_TIN_MEAN, _TIN_STD),
        ])


def _download_and_extract(data_dir: Path) -> Path:
    extracted = data_dir / "tiny-imagenet-200"
    if extracted.exists() and (extracted / "wnids.txt").exists():
        return extracted

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "tiny-imagenet-200.zip"
    if not zip_path.exists():
        logger.info(f"Downloading Tiny-ImageNet to {zip_path} ...")
        urllib.request.urlretrieve(TINY_IMAGENET_URL, zip_path)
    logger.info(f"Extracting Tiny-ImageNet under {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    return extracted


def _build_train_test_pt(extracted_root: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    wnids_path = extracted_root / "wnids.txt"
    with open(wnids_path) as f:
        wnids: List[str] = [line.strip() for line in f if line.strip()]
    wnid_to_class: Dict[str, int] = {w: i for i, w in enumerate(sorted(wnids))}
    assert len(wnid_to_class) == 200, f"Expected 200 classes, got {len(wnid_to_class)}"

    Xs, ys = [], []
    for wnid in sorted(wnids):
        cls = wnid_to_class[wnid]
        img_dir = extracted_root / "train" / wnid / "images"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing class images: {img_dir}")
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            with Image.open(img_dir / fname) as im:
                im = im.convert("RGB")
                Xs.append(np.asarray(im, dtype=np.uint8))
            ys.append(cls)
    X_train = np.stack(Xs, axis=0)
    y_train = np.asarray(ys, dtype=np.int64)
    assert X_train.shape == (100000, 64, 64, 3), f"unexpected train shape {X_train.shape}"
    torch.save([X_train, y_train], dest_dir / "train.pt")
    logger.info(f"  train.pt written: {X_train.shape} uint8 + {y_train.shape} int64")

    val_anno = extracted_root / "val" / "val_annotations.txt"
    val_img_dir = extracted_root / "val" / "images"
    Xs, ys = [], []
    with open(val_anno) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            fname, wnid = parts[0], parts[1]
            cls = wnid_to_class[wnid]
            with Image.open(val_img_dir / fname) as im:
                im = im.convert("RGB")
                Xs.append(np.asarray(im, dtype=np.uint8))
            ys.append(cls)
    X_test = np.stack(Xs, axis=0)
    y_test = np.asarray(ys, dtype=np.int64)
    assert X_test.shape == (10000, 64, 64, 3), f"unexpected test shape {X_test.shape}"
    torch.save([X_test, y_test], dest_dir / "test.pt")
    logger.info(f"  test.pt written: {X_test.shape} uint8 + {y_test.shape} int64")


class TinyImagenetDataset(FederatedDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_dir = self.path_to_data
        self.path_to_data = Path(os.path.join(self.path_to_data, "tiny-imagenet-200-pt"))

        self.jit_augment = transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize(_TIN_MEAN, _TIN_STD),
        ])
        self.jit_normalize = transforms.Compose([
            transforms.Normalize(_TIN_MEAN, _TIN_STD),
        ])

    def download(self):
        if not (self.path_to_data / "train.pt").exists():
            extracted = _download_and_extract(Path(self.data_dir))
            _build_train_test_pt(extracted, Path(self.path_to_data))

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
        assert data_pool in ("server", "train", "test"), "data_pool ∈ {server,train,test}"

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

        transform = tinyImagenetTransformation(augment)

        if val_ratio:
            assert partition.lower() == "train", "val split only from train partition"
            assert seed is not None, "provide deterministic 'seed' for val split"
            dataset = VisionDataset_FL(path_to_data=path, transform=transform)
            val_len = int(val_ratio * len(dataset))
            train_len = len(dataset) - val_len
            splits = torch.utils.data.random_split(
                dataset, [train_len, val_len],
                generator=torch.Generator().manual_seed(seed),
            )
            return [
                DataLoader(
                    ds, batch_size=batch_size, num_workers=num_workers,
                    pin_memory=True, drop_last=False, shuffle=shuffle, **kwargs,
                )
                for ds in splits
            ]

        dataset = VisionDataset_FL(path_to_data=path, transform=transform)
        return DataLoader(
            dataset, batch_size=batch_size, num_workers=num_workers,
            pin_memory=True, drop_last=False, shuffle=shuffle, **kwargs,
        )
