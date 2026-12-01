"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

_DATA_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_NORM_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _load_split(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    if split not in _DATA_CACHE:
        with np.load(DATA / "cifar10k.npz") as d:
            x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"])).permute(0, 3, 1, 2).contiguous()
            y = torch.from_numpy(np.asarray(d[f"y_{split}"], dtype=np.int64))
        _DATA_CACHE[split] = (x, y)
    return _DATA_CACHE[split]


def _norm_tensors(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    if key not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=device, dtype=dtype).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (mean, std)
    return _NORM_CACHE[key]


def _preprocess_on_device(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.to(dtype=torch.float32).mul_(1.0 / 255.0)
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            x = TF.resize(
                x,
                [IMAGE_SIZE, IMAGE_SIZE],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
        mean, std = _norm_tensors(x.device, x.dtype)
        x = (x - mean) / std
    if x.ndim == 4:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def _collate_batch(batch):
    if isinstance(batch, tuple):
        return batch
    xs = torch.stack([item[0] for item in batch])
    ys = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return xs, ys


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        self.x, self.y = _load_split(split)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def __getitems__(self, indices):
        return self.x[indices], self.y[indices]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.10, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("train"),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_batch,
    )


def infer_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("test"),
        batch_size=INFER_BATCH,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_batch,
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_amp = device.type == "cuda"
    model = model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    loss_tensors = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = _preprocess_on_device(x)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    losses = torch.stack(loss_tensors).cpu().tolist()
    print(f"  epoch done ({len(losses)} steps)  tail_mean {float(np.mean(losses[int(len(losses) * 0.8):])):.3f}")
    return losses


def prepare_for_inference(model, device):
    return model.to(device=device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def infer_step(model, x):
    x = _preprocess_on_device(x)
    with torch.amp.autocast(device_type=x.device.type, dtype=torch.float16, enabled=(x.device.type == "cuda")):
        return model(x)
