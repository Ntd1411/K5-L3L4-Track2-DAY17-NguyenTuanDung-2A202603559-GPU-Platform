"""Section 1 · the pipeline you optimise (tag: workers8)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 8
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

_NORM_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def _norm_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    if key not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (mean, std)
    return _NORM_CACHE[key]


def _preprocess_gpu(x_u8: torch.Tensor) -> torch.Tensor:
    mean, std = _norm_tensors(x_u8.device)
    x = x_u8.float().mul_(1.0 / 255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return x.sub_(mean).div_(std)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("train"),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )


def infer_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("test"),
        batch_size=INFER_BATCH,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    loss_tensors = []
    for step, (x, y) in enumerate(loader):
        x = _preprocess_gpu(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
        if step % 100 == 0:
            recent = torch.stack(loss_tensors[-100:]).mean().item()
            print(f"  step {step:4d}  loss {recent:.3f}")
    return torch.stack(loss_tensors).cpu().tolist()


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        model = model.to(dtype=torch.float16, memory_format=torch.channels_last)
    return model


@torch.no_grad()
def infer_step(model, x):
    xp = _preprocess_gpu(x)
    if xp.device.type == "cuda":
        xp = xp.to(dtype=torch.float16, memory_format=torch.channels_last)
    return model(xp)
