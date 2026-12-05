import os
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .fl_dataset import FederatedDataset
from .holdout import holdout_enabled, rows_outside_server_val, take_rows
from .utils import VisionDataset_FL

logger = logging.getLogger(__name__)


def read_femnist_dir(data_dir: str):
    clients = []
    groups = []
    data = defaultdict(lambda: None)

    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    for f in files:
        file_path = os.path.join(data_dir, f)
        with open(file_path, "r") as inf:
            cdata = json.load(inf)
        clients.extend(cdata["users"])
        if "hierarchies" in cdata:
            groups.extend(cdata["hierarchies"])
        data.update(cdata["user_data"])

    clients = list(sorted(data.keys()))
    return clients, groups, data


def _ensure_3ch(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3 and x.size(0) == 1:
        return x.repeat(3, 1, 1)
    return x


def femnistTransformation(augment):
    mean = (0.1307, 0.1307, 0.1307)
    std = (0.3081, 0.3081, 0.3081)

    if augment == "jit":
        return transforms.Compose([
            transforms.ToTensor(),
        ])
    elif augment:
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomAffine(degrees=8, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Lambda(_ensure_3ch),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Lambda(_ensure_3ch),
            transforms.Normalize(mean, std),
        ])


def _save_server_train_val(root_dir, train_x_list, train_y_list, val_ratio=0.1, seed=123):
    if train_x_list:
        gx = np.concatenate(train_x_list, axis=0)
        gy = np.concatenate(train_y_list, axis=0)
    else:
        gx = np.empty((0, 28, 28, 1), dtype=np.uint8)
        gy = np.empty((0,), dtype=np.int64)

    n = gx.shape[0]
    if n == 0 or val_ratio <= 0.0:
        torch.save((gx, gy), os.path.join(root_dir, "train.pt"), pickle_protocol=4)
        return

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(val_ratio * n))) if n > 1 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    torch.save((gx[tr_idx], gy[tr_idx]), os.path.join(root_dir, "train.pt"), pickle_protocol=4)
    torch.save((gx[val_idx], gy[val_idx]), os.path.join(root_dir, "val.pt"),   pickle_protocol=4)


class FemnistDataset(FederatedDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.num_clients = int(self.ckp.config.simulation.num_clients)

        self.jit_augment = transforms.Compose([
            transforms.Lambda(_ensure_3ch),
            transforms.Normalize((0.1307, 0.1307, 0.1307),
                                 (0.3081, 0.3081, 0.3081)),
        ])
        self.jit_normalize = transforms.Compose([
            transforms.Lambda(_ensure_3ch),
            transforms.Normalize((0.1307, 0.1307, 0.1307),
                                 (0.3081, 0.3081, 0.3081)),
        ])

        server_test = os.path.join(self.dataset_fl_root, "test.pt")
        server_train = os.path.join(self.dataset_fl_root, "train.pt")
        reset = bool(getattr(self.ckp.config.data.args, "reset", False))
        marker = os.path.join(self.dataset_fl_root, ".partitions_complete")
        try:
            with open(marker) as _mf:
                marker_ok = (int(_mf.read().strip()) == int(self.num_clients))
        except Exception:
            marker_ok = False
        try:
            n_client_dirs = len([
                d for d in os.listdir(self.dataset_fl_root)
                if d.isdigit() and os.path.isdir(os.path.join(self.dataset_fl_root, d))
            ])
        except FileNotFoundError:
            n_client_dirs = 0
        need_build = (
            (reset and not marker_ok)
            or not (os.path.exists(server_test) and os.path.exists(server_train))
            or n_client_dirs != int(self.num_clients)
            or not marker_ok
        )
        if need_build:
            self.create_fl_partitions()
            try:
                with open(marker, "w") as _mf:
                    _mf.write(str(int(self.num_clients)))
            except Exception as _e:
                print(f"[FEMNIST] WARN could not write completion marker: {_e}")

    def create_fl_partitions(self):
        print("Creating FEMNIST partitions...")

        os.makedirs(self.dataset_fl_root, exist_ok=True)

        try:
            val_ratio = float(self.ckp.config.data.args.server_val_ratio)
        except Exception:
            val_ratio = 0.1
        try:
            seed = int(self.ckp.config.seed)
        except Exception:
            seed = 123

        root = Path(self.path_to_data)
        leaf_train = root / "train"
        leaf_test = root / "test"
        if leaf_train.exists() and leaf_test.exists():
            train_data_dir = str(leaf_train)
            test_data_dir = str(leaf_test)

            train_clients, _, train_data = read_femnist_dir(train_data_dir)
            test_clients, _, test_data = read_femnist_dir(test_data_dir)
            assert set(train_clients) == set(test_clients), "Train/test client sets differ in FEMNIST data"

            total_clients = len(train_clients)
            if self.num_clients > total_clients:
                raise ValueError(f"Requested num_clients={self.num_clients} exceeds available users={total_clients}")

            selected_clients = sorted(train_clients)[: self.num_clients]
            print(f"Partitioning FEMNIST with {len(selected_clients)} clients (LEAF JSON)")

            train_size = 0
            test_size = 0
            server_train_x, server_train_y = [], []
            server_test_x, server_test_y = [], []

            for cid, client_key in enumerate(selected_clients):
                client_dir = os.path.join(self.dataset_fl_root, str(cid))
                os.makedirs(client_dir, exist_ok=True)
                train_pt = os.path.join(client_dir, "train.pt")
                test_pt = os.path.join(client_dir, "test.pt")

                if not (os.path.exists(train_pt) and os.path.exists(test_pt)):
                    tdata = train_data[client_key]
                    vdata = test_data[client_key]

                    xtr = (np.array(tdata["x"]) * 255).astype(np.uint8).reshape(-1, 28, 28, 1)
                    ytr = np.array(tdata["y"], dtype=np.int64)
                    xte = (np.array(vdata["x"]) * 255).astype(np.uint8).reshape(-1, 28, 28, 1)
                    yte = np.array(vdata["y"], dtype=np.int64)

                    torch.save((xtr, ytr), train_pt)
                    torch.save((xte, yte), test_pt)
                else:
                    xtr, ytr = torch.load(train_pt)
                    xte, yte = torch.load(test_pt)

                train_size += xtr.shape[0]
                test_size += xte.shape[0]

                if xtr.shape[0] > 0:
                    server_train_x.append(xtr); server_train_y.append(ytr)
                if xte.shape[0] > 0:
                    server_test_x.append(xte);  server_test_y.append(yte)

            print(f"Train samples: {train_size} | Test samples: {test_size}")

            _save_server_train_val(
                self.dataset_fl_root,
                server_train_x, server_train_y,
                val_ratio=val_ratio, seed=seed
            )

            if server_test_x:
                gx = np.concatenate(server_test_x, axis=0)
                gy = np.concatenate(server_test_y, axis=0)
            else:
                gx = np.empty((0, 28, 28, 1), dtype=np.uint8)
                gy = np.empty((0,), dtype=np.int64)
            torch.save((gx, gy), os.path.join(self.dataset_fl_root, "test.pt"), pickle_protocol=4)
            return

        print("LEAF JSON not found; downloading 'flwrlabs/femnist' from Hugging Face...")
        import sys as _sys
        _shadow = [p for p in _sys.path if p in ('', '.') or p.rstrip('/').endswith('/experiments')]
        for _p in _shadow:
            _sys.path.remove(_p)
        try:
            from datasets import load_dataset, Image as DSImage
        finally:
            _sys.path[0:0] = _shadow
        from io import BytesIO
        from PIL import Image

        ds = load_dataset("flwrlabs/femnist")
        ds = ds.cast_column("image", DSImage(decode=False))
        full = ds["train"]

        by_writer = defaultdict(list)
        for i, ex in enumerate(full):
            wid = str(ex["writer_id"])
            by_writer[wid].append(i)

        writers = sorted(by_writer.keys())
        if self.num_clients > len(writers):
            raise ValueError(f"Requested num_clients={self.num_clients} exceeds available users={len(writers)}")

        selected = writers[: self.num_clients]
        print(f"Partitioning FEMNIST with {len(selected)} clients (Hugging Face)")

        rng = np.random.RandomState(123)
        test_ratio = 0.2

        def _img_from_idx(idx: int) -> np.ndarray:
            raw = full[idx]["image"]["bytes"]
            im = Image.open(BytesIO(raw)).convert("L")
            return np.array(im, dtype=np.uint8)[:, :, None]

        def _label_from_idx(idx: int) -> int:
            ex = full[idx]
            return int(ex["character"]) if "character" in ex else int(ex["label"])

        train_size = 0
        test_size = 0
        server_train_x, server_train_y = [], []
        server_test_x,  server_test_y  = [], []

        for cid, wid in enumerate(selected):
            idxs = by_writer[wid][:]
            rng.shuffle(idxs)
            n = len(idxs)
            n_test = max(1, int(round(test_ratio * n))) if n > 1 else 0
            test_idx = idxs[:n_test]
            train_idx = idxs[n_test:]

            xtr = np.stack([_img_from_idx(i) for i in train_idx]).astype(np.uint8) if train_idx else np.empty((0, 28, 28, 1), dtype=np.uint8)
            ytr = np.array([_label_from_idx(i) for i in train_idx], dtype=np.int64) if train_idx else np.empty((0,), dtype=np.int64)
            xte = np.stack([_img_from_idx(i) for i in test_idx]).astype(np.uint8) if test_idx else np.empty((0, 28, 28, 1), dtype=np.uint8)
            yte = np.array([_label_from_idx(i) for i in test_idx], dtype=np.int64) if test_idx else np.empty((0,), dtype=np.int64)

            client_dir = os.path.join(self.dataset_fl_root, str(cid))
            os.makedirs(client_dir, exist_ok=True)
            torch.save((xtr, ytr), os.path.join(client_dir, "train.pt"))
            torch.save((xte, yte), os.path.join(client_dir, "test.pt"))

            train_size += xtr.shape[0]
            test_size  += xte.shape[0]
            if xtr.shape[0] > 0:
                server_train_x.append(xtr); server_train_y.append(ytr)
            if xte.shape[0] > 0:
                server_test_x.append(xte);  server_test_y.append(yte)

        print(f"Train samples: {train_size} | Test samples: {test_size}")

        _save_server_train_val(
            self.dataset_fl_root,
            server_train_x, server_train_y,
            val_ratio=val_ratio, seed=seed
        )

        if server_test_x:
            gx = np.concatenate(server_test_x, axis=0)
            gy = np.concatenate(server_test_y, axis=0)
        else:
            gx = np.empty((0, 28, 28, 1), dtype=np.uint8)
            gy = np.empty((0,), dtype=np.int64)
        _rng = np.random.RandomState(1234)
        _perm = _rng.permutation(len(gy))
        gx, gy = gx[_perm], gy[_perm]
        torch.save((gx, gy), os.path.join(self.dataset_fl_root, "test.pt"), pickle_protocol=4)

    def download(self):
        return

    def _without_server_val(self, dataset):
        if not holdout_enabled(self.ckp.config.data.args):
            return dataset
        keep = rows_outside_server_val(dataset.data, dataset.targets, os.path.join(self.dataset_fl_root, "val.pt"))
        if keep is None or len(keep) == len(dataset):
            return dataset
        if not getattr(self, "_holdout_said", False):
            print(f"[HOLDOUT] {len(dataset) - len(keep)} of {len(dataset)} client training rows are server validation rows and are left out")
            self._holdout_said = True
        dataset.data = take_rows(dataset.data, keep)
        dataset.targets = take_rows(dataset.targets, keep)
        return dataset

    def get_available_training_clients(self) -> List[int]:
        return list(range(self.num_clients))

    def get_dataloader(
        self,
        data_pool,
        partition,
        batch_size,
        num_workers,
        augment,
        shuffle=False,
        cid=None,
        path=None,
        val_ratio=0.0,
        seed=None,
        **kwargs,
    ):
        data_pool = data_pool.lower()
        partition = partition.lower()
        assert data_pool in ("server", "train", "test"), "Data pool must be in server, train, or test"
        assert partition in ("train", "val", "test"), "Partition must be train, val, or test"

        if path is not None and os.path.exists(path):
            prefix_path = path if cid is None else os.path.join(path, str(cid))
            pt_path = os.path.join(prefix_path, f"{partition}.pt")
        else:
            if data_pool == "server":
                assert cid is None
                pt_path = os.path.join(self.dataset_fl_root, f"{partition}.pt")
            elif data_pool in ("train", "test"):
                if cid is None:
                    pt_path = os.path.join(self.dataset_fl_root, f"{partition}.pt")
                else:
                    pt_path = os.path.join(self.dataset_fl_root, str(cid), f"{partition}.pt")
            else:
                raise ValueError(f"Unknown data_pool: {data_pool}")

        if data_pool == "server" and partition == "val" and not os.path.exists(pt_path):
            train_pt = os.path.join(self.dataset_fl_root, "train.pt")
            if not os.path.exists(train_pt):
                raise FileNotFoundError(f"Server train.pt not found at {train_pt}")
            Xtr, Ytr = torch.load(train_pt)
            n = len(Xtr)
            if n == 0:
                torch.save((Xtr, Ytr), pt_path, pickle_protocol=4)
            else:
                try:
                    val_ratio_cfg = float(self.ckp.config.data.args.server_val_ratio)
                except Exception:
                    val_ratio_cfg = 0.1
                seed_cfg = int(seed) if seed is not None else int(getattr(self.ckp.config, "seed", 123))
                rng = np.random.RandomState(seed_cfg + 999)
                perm = rng.permutation(n)
                n_val = max(1, int(round(val_ratio_cfg * n))) if n > 1 else 0
                val_idx = perm[:n_val]
                Xv, Yv = Xtr[val_idx], Ytr[val_idx]
                torch.save((Xv, Yv), pt_path, pickle_protocol=4)

        transform = femnistTransformation(augment)

        if val_ratio and partition == "train" and cid is not None:
            assert seed is not None, "Provide 'seed' for deterministic FEMNIST client val split"

            dataset = self._without_server_val(VisionDataset_FL(path_to_data=pt_path, transform=transform))
            val_len = int(val_ratio * len(dataset))
            train_len = len(dataset) - val_len

            splits = torch.utils.data.random_split(
                dataset,
                [train_len, val_len],
                generator=torch.Generator().manual_seed(seed),
            )

            return [
                DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
                           pin_memory=True, drop_last=False, shuffle=shuffle, **kwargs)
                for ds in splits
            ]

        else:
            dataset = VisionDataset_FL(path_to_data=pt_path, transform=transform)
            if partition == "train" and cid is not None:
                dataset = self._without_server_val(dataset)
            if (data_pool == "server" and partition in ("test", "val")
                    and os.environ.get("SNOWFL_SERVER_EVAL_PERM", "0") == "1"):
                _perm = np.random.RandomState(1234 if partition == "test" else 4321).permutation(len(dataset))
                dataset = torch.utils.data.Subset(dataset, _perm.tolist())
                if not getattr(self, "_eval_perm_said", False):
                    print(f"[EVAL-PERM] server {partition} order permuted at load (n={len(dataset)}, fixed seed)")
                    self._eval_perm_said = True
            return DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
                shuffle=shuffle,
                **kwargs,
            )
