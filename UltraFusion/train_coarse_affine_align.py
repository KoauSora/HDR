from __future__ import annotations

import os
import math
import random
from argparse import ArgumentParser
from typing import List

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import ToTensor
from PIL import Image
from tqdm import tqdm

from model.coarse_affine_align import CoarseAffineAlignNet, warp_affine


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# utils
# =========================================================


def list_images(root: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    out: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(exts):
                out.append(os.path.join(dirpath, fn))
    out.sort()
    if not out:
        raise RuntimeError(f"No images found under {root}")
    return out


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def sobel_mag(y: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=y.device,
        dtype=y.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=y.device,
        dtype=y.dtype,
    ).view(1, 1, 3, 3)
    dx = F.conv2d(y, kx, padding=1)
    dy = F.conv2d(y, ky, padding=1)
    return torch.sqrt(dx * dx + dy * dy + 1e-6)


def normalize_per_image(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True).clamp_min(eps)
    return (x - mean) / std


def affine_identity(batch: int, device, dtype) -> torch.Tensor:
    return torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).repeat(batch, 1, 1)


def theta_to_vec(theta: torch.Tensor) -> torch.Tensor:
    return theta.reshape(theta.shape[0], 6)


# =========================================================
# synthetic exposure / degradation
# =========================================================


def random_exposure_like_hdr(img: torch.Tensor) -> torch.Tensor:
    """
    Make the pair look more like OE / UE instead of just simple gamma changes.
    img: (3,H,W) in [0,1]
    """
    x = img.clamp(0, 1)

    gain = 2 ** random.uniform(-2.5, 2.5)
    x = (x * gain).clamp(0, 1)

    gamma = random.uniform(0.7, 1.6)
    x = x.pow(gamma)

    color_scale = torch.tensor(
        [random.uniform(0.9, 1.1), random.uniform(0.9, 1.1), random.uniform(0.9, 1.1)],
        dtype=x.dtype,
        device=x.device,
    ).view(3, 1, 1)
    x = (x * color_scale).clamp(0, 1)

    if random.random() < 0.7:
        clip_point = random.uniform(0.75, 0.98)
        x = torch.where(x > clip_point, torch.ones_like(x), x)

    if random.random() < 0.7:
        black_point = random.uniform(0.0, 0.12)
        x = torch.where(x < black_point, torch.zeros_like(x), x)

    if random.random() < 0.25:
        x = F.avg_pool2d(x.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)

    if random.random() < 0.5:
        noise_std = random.uniform(0.002, 0.02)
        y = 0.299 * x[0:1] + 0.587 * x[1:2] + 0.114 * x[2:3]
        dark_weight = (1.0 - y).clamp(0, 1)
        noise = torch.randn_like(x) * noise_std * (0.3 + 0.7 * dark_weight)
        x = (x + noise).clamp(0, 1)

    return x.clamp(0, 1)


# =========================================================
# geometry synthesis
# =========================================================


def sample_affine_theta(
    batch: int,
    device,
    dtype,
    max_translate: float = 0.12,
    max_rotate_deg: float = 8.0,
    min_scale: float = 0.95,
    max_scale: float = 1.05,
    max_shear_deg: float = 3.0,
) -> torch.Tensor:
    """
    theta in normalized affine_grid coordinates.
    This theta warps src -> ref by grid_sample convention.
    """
    thetas = []
    for _ in range(batch):
        ang = math.radians(random.uniform(-max_rotate_deg, max_rotate_deg))
        shx = math.radians(random.uniform(-max_shear_deg, max_shear_deg))
        shy = math.radians(random.uniform(-max_shear_deg, max_shear_deg))
        sx = random.uniform(min_scale, max_scale)
        sy = random.uniform(min_scale, max_scale)
        tx = random.uniform(-max_translate, max_translate)
        ty = random.uniform(-max_translate, max_translate)

        c = math.cos(ang)
        s = math.sin(ang)

        a00 = sx * c
        a01 = -sy * s
        a10 = sx * s
        a11 = sy * c

        a01 += math.tan(shx)
        a10 += math.tan(shy)

        theta = torch.tensor([[a00, a01, tx], [a10, a11, ty]], device=device, dtype=dtype)
        thetas.append(theta)
    return torch.stack(thetas, dim=0)


# =========================================================
# dataset
# =========================================================


class SyntheticAffineExposureDataset(Dataset):
    """
    Build (src, ref, gt_theta) from a single natural image:
      - random crop as canonical scene
      - warp canonical by gt_theta to create src geometry
      - apply two independent exposure / degradation processes

    gt_theta is the transform that should align src -> ref.
    """

    def __init__(self, root: str, crop_size: int = 320) -> None:
        self.paths = list_images(root)
        self.crop_size = crop_size
        self.to_tensor = ToTensor()

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.to_tensor(img)  # (3,H,W) in [0,1]

    def _random_crop(self, x: torch.Tensor, cs: int) -> torch.Tensor:
        _, h, w = x.shape
        if h < cs or w < cs:
            scale = cs / min(h, w)
            new_h = int(round(h * scale))
            new_w = int(round(w * scale))
            x = F.interpolate(
                x.unsqueeze(0),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            _, h, w = x.shape

        top = random.randint(0, h - cs)
        left = random.randint(0, w - cs)
        return x[:, top : top + cs, left : left + cs]

    def __getitem__(self, idx: int):
        x = self._load(self.paths[idx])
        x = self._random_crop(x, self.crop_size)

        canon = x.unsqueeze(0)  # (1,3,H,W)
        gt_theta = sample_affine_theta(batch=1, device=canon.device, dtype=canon.dtype)[0]  # (2,3)

        src = warp_affine(canon, gt_theta.unsqueeze(0), padding_mode="border")[0]
        ref = canon[0]

        src = random_exposure_like_hdr(src)
        ref = random_exposure_like_hdr(ref)

        return {"src": src, "ref": ref, "theta": gt_theta.reshape(6)}


# =========================================================
# loss
# =========================================================


class CoarseAlignLoss(nn.Module):
    def __init__(
        self,
        w_theta: float = 1.0,
        w_photo: float = 0.15,
        w_edge: float = 0.25,
        w_identity: float = 0.02,
    ) -> None:
        super().__init__()
        self.w_theta = w_theta
        self.w_photo = w_photo
        self.w_edge = w_edge
        self.w_identity = w_identity
        self.reg = nn.SmoothL1Loss(beta=0.02)

    def forward(
        self,
        pred_theta: torch.Tensor,  # (B,6)
        gt_theta: torch.Tensor,  # (B,6)
        warped: torch.Tensor,  # (B,3,H,W)
        ref: torch.Tensor,  # (B,3,H,W)
    ):
        loss_theta = self.reg(pred_theta, gt_theta)

        wy = normalize_per_image(rgb_to_y(warped))
        ry = normalize_per_image(rgb_to_y(ref))
        loss_photo = F.l1_loss(wy, ry)

        we = normalize_per_image(sobel_mag(wy))
        re = normalize_per_image(sobel_mag(ry))
        loss_edge = F.l1_loss(we, re)

        id_theta = affine_identity(pred_theta.shape[0], pred_theta.device, pred_theta.dtype)
        loss_identity = F.l1_loss(pred_theta, theta_to_vec(id_theta))

        total = (
            self.w_theta * loss_theta
            + self.w_photo * loss_photo
            + self.w_edge * loss_edge
            + self.w_identity * loss_identity
        )

        metrics = {
            "loss": total.detach(),
            "loss_theta": loss_theta.detach(),
            "loss_photo": loss_photo.detach(),
            "loss_edge": loss_edge.detach(),
            "loss_identity": loss_identity.detach(),
        }
        return total, metrics


# =========================================================
# train / eval
# =========================================================


@torch.no_grad()
def run_val(model, loader, criterion, device):
    model.eval()
    meter = {k: 0.0 for k in ["loss", "loss_theta", "loss_photo", "loss_edge", "loss_identity"]}
    count = 0

    for batch in loader:
        src = batch["src"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True)
        gt_theta = batch["theta"].to(device, non_blocking=True)

        out = model(src, ref)
        pred_theta = out.theta.reshape(src.shape[0], 6)
        loss, metrics = criterion(pred_theta, gt_theta, out.warped, ref)

        bs = src.shape[0]
        count += bs
        for k in meter:
            meter[k] += float(metrics[k]) * bs

    for k in meter:
        meter[k] /= max(count, 1)

    model.train()
    return meter


def save_ckpt(path: str, model, optimizer, step: int):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, path)


def main(args):
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    train_set = SyntheticAffineExposureDataset(root=args.data_root, crop_size=args.crop_size)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    val_loader = None
    if args.val_root:
        val_set = SyntheticAffineExposureDataset(root=args.val_root, crop_size=args.crop_size)
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2),
            drop_last=False,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )

    model = CoarseAffineAlignNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = bool(device.type == "cuda" and args.amp)
    use_fp16 = bool(amp_enabled and args.amp_dtype == "fp16")
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    criterion = CoarseAlignLoss(
        w_theta=args.w_theta,
        w_photo=args.w_photo,
        w_edge=args.w_edge,
        w_identity=args.w_identity,
    )

    model.train()
    step = 0
    best_val = float("inf")
    pbar = tqdm(total=args.steps, unit="step")

    it = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        src = batch["src"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True)
        gt_theta = batch["theta"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            out = model(src, ref)
            pred_theta = out.theta.reshape(src.shape[0], 6)
            loss, metrics = criterion(pred_theta, gt_theta, out.warped, ref)

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update(0.0)
            pbar.set_description("loss=nan (skip)")
            continue

        optimizer.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if args.grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step += 1
        pbar.update(1)
        if args.log_every > 0 and (step % args.log_every == 0 or step == 1):
            pbar.set_description(
                f"loss={metrics['loss']:.4f} "
                f"theta={metrics['loss_theta']:.4f} "
                f"photo={metrics['loss_photo']:.4f} "
                f"edge={metrics['loss_edge']:.4f}"
            )

        if args.save_every > 0 and step % args.save_every == 0:
            save_ckpt(args.save_path, model, optimizer, step)

        if val_loader is not None and args.val_every > 0 and step % args.val_every == 0:
            val_metrics = run_val(model, val_loader, criterion, device)
            print("\n[VAL] " + " ".join([f"{k}={v:.6f}" for k, v in val_metrics.items()]))
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_path = os.path.splitext(args.save_path)[0] + "_best.pt"
                save_ckpt(best_path, model, optimizer, step)
                print(f"[VAL] saved best to {best_path}")

    pbar.close()
    save_ckpt(args.save_path, model, optimizer, step)
    print(f"saved final checkpoint to {args.save_path}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--val_root", type=str, default="")
    parser.add_argument("--save_path", type=str, default="ckpts/coarse_affine_align.pt")

    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=320)

    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--w_theta", type=float, default=1.0)
    parser.add_argument("--w_photo", type=float, default=0.15)
    parser.add_argument("--w_edge", type=float, default=0.25)
    parser.add_argument("--w_identity", type=float, default=0.02)

    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--val_every", type=int, default=4000)
    parser.add_argument("--log_every", type=int, default=10)

    args = parser.parse_args()
    main(args)

