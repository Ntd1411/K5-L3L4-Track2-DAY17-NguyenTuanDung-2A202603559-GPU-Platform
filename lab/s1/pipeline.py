"""Section 1 · the pipeline you optimise (tag: batch_io)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return self.tf(img), int(self.y[i])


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
    model.train()
    loss_tensors = []
    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_tensors.append(loss.detach())
        if step % 100 == 0:
            recent = torch.stack(loss_tensors[-100:]).mean().item()
            print(f"  step {step:4d}  loss {recent:.3f}")
    return torch.stack(loss_tensors).cpu().tolist()


def prepare_for_inference(model, device):
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    return model(x)
