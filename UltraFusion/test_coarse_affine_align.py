"""
Evaluate coarse affine alignment checkpoint.

Modes:
  - synthetic: held-out natural images + same synthetic pipeline as training (gt_theta matches
    train_coarse_affine_align.SyntheticAffineExposureDataset).
  - real: UE/OE folder layout, no GT — structure / edge metrics + before/after visualizations.

Run from UltraFusion directory:
  python test_coarse_affine_align.py --ckpt ckpts/coarse_affine_align.pt --mode synthetic ...
"""
from __future__ import annotations

import glob
import os
import random
from argparse import ArgumentParser
from typing import List, Tuple

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from torchvision.utils import make_grid, save_image
from PIL import Image
from tqdm import tqdm

from model.coarse_affine_align import CoarseAffineAlignNet

# Keep geometry + exposure identical to training (avoid theta / warp drift).
from train_coarse_affine_align import (
    list_images,
    random_exposure_like_hdr,
    sample_affine_theta,
    warp_affine,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def normalize_per_image(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True).clamp_min(eps)
    return (x - mean) / std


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


def structural_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ay = normalize_per_image(rgb_to_y(a))
    by = normalize_per_image(rgb_to_y(b))
    return (ay - by).abs().mean()


def edge_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ay = normalize_per_image(rgb_to_y(a))
    by = normalize_per_image(rgb_to_y(b))
    ae = normalize_per_image(sobel_mag(ay))
    be = normalize_per_image(sobel_mag(by))
    return (ae - be).abs().mean()


def save_pair_viz(path: str, src: torch.Tensor, ref: torch.Tensor, aligned: torch.Tensor) -> None:
    diff_before = (src - ref).abs()
    diff_after = (aligned - ref).abs()
    grid = make_grid(
        [src, ref, aligned, diff_before, diff_after],
        nrow=5,
        normalize=True,
        scale_each=True,
    )
    save_image(grid, path)


class SyntheticAffineEvalDataset(Dataset):
    """
    Same (src, ref, theta) construction as training SyntheticAffineExposureDataset,
    but draws random crops from a held-out image list and supports num_samples != len(paths).
    """

    def __init__(self, root: str, crop_size: int, num_samples: int, seed: int) -> None:
        self.paths = list_images(root)
        self.crop_size = crop_size
        self.num_samples = num_samples
        self.seed = seed
        self.to_tensor = ToTensor()

    def __len__(self) -> int:
        return self.num_samples

    def _load(self, path: str) -> torch.Tensor:
        return self.to_tensor(Image.open(path).convert("RGB"))

    def _random_crop(self, x: torch.Tensor, cs: int, rng: random.Random) -> torch.Tensor:
        _, h, w = x.shape
        if h < cs or w < cs:
            scale = cs / min(h, w)
            nh, nw = int(round(h * scale)), int(round(w * scale))
            x = F.interpolate(x.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
            _, h, w = x.shape
        top = rng.randint(0, h - cs)
        left = rng.randint(0, w - cs)
        return x[:, top : top + cs, left : left + cs]

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx)
        path = self.paths[rng.randrange(len(self.paths))]
        x = self._load(path)
        x = self._random_crop(x, self.crop_size, rng)

        canon = x.unsqueeze(0)
        gt_theta = sample_affine_theta(1, device=canon.device, dtype=canon.dtype)[0]
        src = warp_affine(canon, gt_theta.unsqueeze(0), padding_mode="border")[0]
        ref = canon[0]
        src = random_exposure_like_hdr(src)
        ref = random_exposure_like_hdr(ref)

        return {"src": src, "ref": ref, "theta": gt_theta.reshape(6)}


class RealPairDataset(Dataset):
    def __init__(self, root: str) -> None:
        self.samples: List[Tuple[str, str, str]] = []
        scenes = sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p)))
        for scene in scenes:
            d = os.path.join(root, scene)
            ue = sorted(glob.glob(os.path.join(d, "*ue.*")) + glob.glob(os.path.join(d, "*UE.*")))
            oe = sorted(glob.glob(os.path.join(d, "*oe.*")) + glob.glob(os.path.join(d, "*OE.*")))
            if ue and oe:
                self.samples.append((scene, ue[0], oe[0]))
        if not self.samples:
            raise RuntimeError(f"No real ue/oe pairs found under {root}")
        self.to_tensor = ToTensor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        scene, ue_path, oe_path = self.samples[idx]
        ue = self.to_tensor(Image.open(ue_path).convert("RGB"))
        oe = self.to_tensor(Image.open(oe_path).convert("RGB"))
        _, h1, w1 = ue.shape
        _, h2, w2 = oe.shape
        h, w = min(h1, h2), min(w1, w2)
        t1, l1 = (h1 - h) // 2, (w1 - w) // 2
        t2, l2 = (h2 - h) // 2, (w2 - w) // 2
        ue = ue[:, t1 : t1 + h, l1 : l1 + w]
        oe = oe[:, t2 : t2 + h, l2 : l2 + w]
        return {"name": scene, "src": ue, "ref": oe}


def load_model(ckpt_path: str, device: torch.device, base: int) -> CoarseAffineAlignNet:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = CoarseAffineAlignNet(base=base).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def eval_synthetic(args, model: CoarseAffineAlignNet, device: torch.device) -> None:
    if not args.data_root:
        raise ValueError("--data_root is required for mode=synthetic/both")
    ds = SyntheticAffineEvalDataset(
        root=args.data_root,
        crop_size=args.crop_size,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    meter = {
        "theta_mae": 0.0,
        "struct_before": 0.0,
        "struct_after": 0.0,
        "edge_before": 0.0,
        "edge_after": 0.0,
    }
    count = 0
    os.makedirs(args.out_dir, exist_ok=True)
    viz_left = args.viz_count
    viz_idx = 0

    for batch in tqdm(loader, desc="synthetic"):
        src = batch["src"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True)
        gt_theta = batch["theta"].to(device, non_blocking=True)

        if args.amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(src, ref)
        else:
            out = model(src, ref)

        pred_theta = out.theta.reshape(src.shape[0], 6)
        aligned = out.warped.float() if out.warped.dtype != torch.float32 else out.warped

        bs = src.shape[0]
        count += bs
        meter["theta_mae"] += (pred_theta - gt_theta).abs().mean().item() * bs
        meter["struct_before"] += structural_l1(src, ref).item() * bs
        meter["struct_after"] += structural_l1(aligned, ref).item() * bs
        meter["edge_before"] += edge_l1(src, ref).item() * bs
        meter["edge_after"] += edge_l1(aligned, ref).item() * bs

        if viz_left > 0:
            for i in range(bs):
                if viz_left <= 0:
                    break
                save_pair_viz(
                    os.path.join(args.out_dir, f"synthetic_{viz_idx:05d}.png"),
                    src[i].detach().cpu(),
                    ref[i].detach().cpu(),
                    aligned[i].detach().cpu(),
                )
                viz_idx += 1
                viz_left -= 1

    for k in meter:
        meter[k] /= max(count, 1)

    print("\n[SYNTHETIC] (gt_theta matches training dataset)")
    for k, v in meter.items():
        print(f"  {k}: {v:.6f}")
    print(f"  struct improvement: {meter['struct_before'] - meter['struct_after']:.6f}")
    print(f"  edge improvement:   {meter['edge_before'] - meter['edge_after']:.6f}")


@torch.no_grad()
def eval_real(args, model: CoarseAffineAlignNet, device: torch.device) -> None:
    ds = RealPairDataset(args.real_root)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    meter = {
        "struct_before": 0.0,
        "struct_after": 0.0,
        "edge_before": 0.0,
        "edge_after": 0.0,
    }
    count = 0
    os.makedirs(args.out_dir, exist_ok=True)

    for batch in tqdm(loader, desc="real"):
        name = batch["name"][0]
        src = batch["src"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True)

        if args.amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(src, ref)
        else:
            out = model(src, ref)
        aligned = out.warped.float() if out.warped.dtype != torch.float32 else out.warped

        count += 1
        meter["struct_before"] += structural_l1(src, ref).item()
        meter["struct_after"] += structural_l1(aligned, ref).item()
        meter["edge_before"] += edge_l1(src, ref).item()
        meter["edge_after"] += edge_l1(aligned, ref).item()

        save_pair_viz(
            os.path.join(args.out_dir, f"{name}.png"),
            src[0].detach().cpu(),
            ref[0].detach().cpu(),
            aligned[0].detach().cpu(),
        )

    for k in meter:
        meter[k] /= max(count, 1)

    print("\n[REAL]")
    for k, v in meter.items():
        print(f"  {k}: {v:.6f}")
    print(f"  struct improvement: {meter['struct_before'] - meter['struct_after']:.6f}")
    print(f"  edge improvement:   {meter['edge_before'] - meter['edge_after']:.6f}")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--mode", type=str, default="both", choices=["synthetic", "real", "both"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--data_root", type=str, default="", help="Held-out images for synthetic eval")
    parser.add_argument("--real_root", type=str, default="", help="data/real_pairs/... layout")
    parser.add_argument("--out_dir", type=str, default="results/coarse_align_eval")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=384)
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--viz_count", type=int, default=20)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--amp", action="store_true", help="Use bf16 autocast on CUDA for faster eval")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = load_model(args.ckpt, device, args.base)

    if args.mode in ("synthetic", "both"):
        eval_synthetic(args, model, device)
    if args.mode in ("real", "both"):
        if not args.real_root:
            raise ValueError("--real_root is required for mode=real/both")
        eval_real(args, model, device)


if __name__ == "__main__":
    main()
