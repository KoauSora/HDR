"""
Finetune RAFT only for exposure-robust pre-alignment (UE/OE), matching inference.mef skeleton:
  optional coarse affine (frozen) -> IMF -> bidirectional RAFT -> backward_warp + FB consistency.

Requires CUDA: utils.flow.IMF uses .cuda() internally.

Run from UltraFusion/:
  python train_raft_exposure_ft.py --train_root data/MEFB --raft_ckpt ckpts/raft-sintel.pth ...
"""
from __future__ import annotations

import glob
import os
import random
from argparse import ArgumentParser, Namespace
from collections import OrderedDict
from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from PIL import Image
from tqdm import tqdm

from model.coarse_affine_align import CoarseAffineAlignNet
from model.raft.raft import RAFT
from utils.flow import IMF, backward_warp, forward_backward_consistency_check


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


def edge_aware_smoothness(flow: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """flow: (B,2,H,W), image: (B,3,H,W)"""
    y = rgb_to_y(image)
    img_dx = torch.abs(y[:, :, :, 1:] - y[:, :, :, :-1])
    img_dy = torch.abs(y[:, :, 1:, :] - y[:, :, :-1, :])
    flow_dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])
    flow_dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
    wx = torch.exp(-10.0 * img_dx)
    wy = torch.exp(-10.0 * img_dy)
    loss_x = (flow_dx * wx).mean()
    loss_y = (flow_dy * wy).mean()
    return loss_x + loss_y


def raft_args() -> Namespace:
    """Minimal args namespace for RAFT.__init__ (same pattern as inference.py)."""
    a = Namespace()
    a.dropout = 0
    a.alternate_corr = False
    return a


def save_ckpt(path: str, raft: nn.Module, optimizer: torch.optim.Optimizer, step: int, best_metric: float | None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "raft": raft.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_metric": best_metric,
        },
        path,
    )


class RealUEOEDataset(Dataset):
    """root/scene/*ue.* and *oe.* (same layout as MEFB / test_coarse_affine_align)."""

    def __init__(self, root: str, crop_size: int, random_crop: bool) -> None:
        self.samples: List[Tuple[str, str, str]] = []
        scenes = sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p)))
        for scene in scenes:
            d = os.path.join(root, scene)
            ue = sorted(glob.glob(os.path.join(d, "*ue.*")) + glob.glob(os.path.join(d, "*UE.*")))
            oe = sorted(glob.glob(os.path.join(d, "*oe.*")) + glob.glob(os.path.join(d, "*OE.*")))
            if ue and oe:
                self.samples.append((scene, ue[0], oe[0]))
        if not self.samples:
            raise RuntimeError(f"No ue/oe pairs found under {root}")
        self.crop_size = crop_size
        self.random_crop = random_crop
        self.to_tensor = ToTensor()

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: str) -> torch.Tensor:
        return self.to_tensor(Image.open(path).convert("RGB"))

    def _crop_pair(self, a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h1, w1 = a.shape
        _, h2, w2 = b.shape
        h, w = min(h1, h2), min(w1, w2)
        t1, l1 = (h1 - h) // 2, (w1 - w) // 2
        t2, l2 = (h2 - h) // 2, (w2 - w) // 2
        a = a[:, t1 : t1 + h, l1 : l1 + w]
        b = b[:, t2 : t2 + h, l2 : l2 + w]
        cs = self.crop_size
        if h < cs or w < cs:
            scale = cs / min(h, w)
            nh, nw = int(round(h * scale)), int(round(w * scale))
            a = F.interpolate(a.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
            b = F.interpolate(b.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
            _, h, w = a.shape
        if self.random_crop:
            top = random.randint(0, h - cs)
            left = random.randint(0, w - cs)
        else:
            top = (h - cs) // 2
            left = (w - cs) // 2
        a = a[:, top : top + cs, left : left + cs]
        b = b[:, top : top + cs, left : left + cs]
        return a, b

    def __getitem__(self, idx: int):
        name, ue_path, oe_path = self.samples[idx]
        ue = self._load(ue_path)
        oe = self._load(oe_path)
        ue, oe = self._crop_pair(ue, oe)
        return {"name": name, "ue": ue, "oe": oe}


@torch.no_grad()
def apply_coarse_align(
    model: CoarseAffineAlignNet,
    ue: torch.Tensor,
    oe: torch.Tensor,
    infer_size: int | None,
) -> torch.Tensor:
    """Align UE toward OE; if infer_size set, predict theta at low-res then grid_sample full-res UE."""
    if infer_size is None or infer_size <= 0:
        return model(ue, oe).warped.clamp(0, 1)
    _, _, h, w = ue.shape
    ue_s = F.interpolate(ue, size=(infer_size, infer_size), mode="bilinear", align_corners=False)
    oe_s = F.interpolate(oe, size=(infer_size, infer_size), mode="bilinear", align_corners=False)
    theta = model(ue_s, oe_s).theta
    grid = F.affine_grid(theta, size=ue.shape, align_corners=True)
    return F.grid_sample(ue, grid, mode="bilinear", padding_mode="border", align_corners=True).clamp(0, 1)


def build_raft(raft_ckpt: str, device: torch.device) -> RAFT:
    flow_sd = torch.load(raft_ckpt, map_location="cpu")
    raft = RAFT(raft_args()).to(device)
    new_sd = OrderedDict()
    for k, v in flow_sd.items():
        new_sd[k.replace("module.", "")] = v
    raft.load_state_dict(new_sd, strict=True)
    return raft


def imf_batched(ue: torch.Tensor, oe: torch.Tensor) -> torch.Tensor:
    """IMF() in utils/flow.py only supports batch size 1; stack per-sample outputs."""
    outs = []
    for b in range(ue.shape[0]):
        outs.append(IMF(ue[b : b + 1], oe[b : b + 1]))
    return torch.cat(outs, dim=0)


def build_coarse(ckpt: str, base: int, device: torch.device) -> CoarseAffineAlignNet | None:
    if not ckpt:
        return None
    sd_obj = torch.load(ckpt, map_location="cpu")
    state = sd_obj["state_dict"] if isinstance(sd_obj, dict) and "state_dict" in sd_obj else sd_obj
    coarse = CoarseAffineAlignNet(base=base).to(device)
    coarse.load_state_dict(state, strict=True)
    coarse.eval()
    for p in coarse.parameters():
        p.requires_grad = False
    return coarse


class FlowFineTuneLoss(nn.Module):
    def __init__(
        self,
        w_struct: float,
        w_edge: float,
        w_fb: float,
        w_smooth: float,
    ) -> None:
        super().__init__()
        self.w_struct = w_struct
        self.w_edge = w_edge
        self.w_fb = w_fb
        self.w_smooth = w_smooth

    def forward(
        self,
        src_to_ref: torch.Tensor,
        ref: torch.Tensor,
        flow12: torch.Tensor,
        flow21: torch.Tensor,
        soft_mask: torch.Tensor,
        ue_for_smooth: torch.Tensor,
        oe_for_smooth: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        sy = normalize_per_image(rgb_to_y(src_to_ref))
        ry = normalize_per_image(rgb_to_y(ref))
        loss_struct = (soft_mask * (sy - ry).abs()).mean()

        se = normalize_per_image(sobel_mag(sy))
        re = normalize_per_image(sobel_mag(ry))
        loss_edge = (soft_mask * (se - re).abs()).mean()

        fb12 = flow12 + backward_warp(flow21, flow12)
        fb21 = flow21 + backward_warp(flow12, flow21)
        loss_fb = fb12.abs().mean() + fb21.abs().mean()

        loss_smooth = edge_aware_smoothness(flow12, ue_for_smooth) + edge_aware_smoothness(flow21, oe_for_smooth)

        total = (
            self.w_struct * loss_struct
            + self.w_edge * loss_edge
            + self.w_fb * loss_fb
            + self.w_smooth * loss_smooth
        )
        metrics = {
            "loss": total.detach(),
            "loss_struct": loss_struct.detach(),
            "loss_edge": loss_edge.detach(),
            "loss_fb": loss_fb.detach(),
            "loss_smooth": loss_smooth.detach(),
        }
        return total, metrics


def prealign_forward(
    raft: RAFT,
    coarse: CoarseAffineAlignNet | None,
    ue: torch.Tensor,
    oe: torch.Tensor,
    coarse_infer_size: int | None,
    raft_iters: int,
    soft_mask_beta: float,
    use_amp: bool,
) -> dict[str, torch.Tensor]:
    """
    Match inference.mef (prealign path): UE -> optional coarse -> IMF(UE, OE) -> RAFT -> warp & masks.
    img12_flow: from (ue_imf, oe); img21_flow: from (oe, ue_imf).

    IMF stays in float32 (outside autocast); only RAFT runs in autocast when use_amp.
    """
    ue = ue.float()
    oe = oe.float()
    if coarse is not None:
        with torch.no_grad():
            ue = apply_coarse_align(coarse, ue, oe, coarse_infer_size)

    ue_imf = imf_batched(ue, oe).float()

    if use_amp:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            _, img12_flow = raft(ue_imf * 2.0 - 1.0, oe * 2.0 - 1.0, iters=raft_iters, test_mode=True)
            _, img21_flow = raft(oe * 2.0 - 1.0, ue_imf * 2.0 - 1.0, iters=raft_iters, test_mode=True)
    else:
        _, img12_flow = raft(ue_imf * 2.0 - 1.0, oe * 2.0 - 1.0, iters=raft_iters, test_mode=True)
        _, img21_flow = raft(oe * 2.0 - 1.0, ue_imf * 2.0 - 1.0, iters=raft_iters, test_mode=True)

    img12_flow = img12_flow.float()
    img21_flow = img21_flow.float()

    src_to_ref = backward_warp(ue, img21_flow)
    fwd_occ, _bwd_occ = forward_backward_consistency_check(img12_flow, img21_flow)
    occ_mask = fwd_occ.unsqueeze(1)

    fb_err = torch.norm(img12_flow + backward_warp(img21_flow, img12_flow), dim=1, keepdim=True)
    soft_mask = torch.exp(-soft_mask_beta * fb_err)

    return {
        "ue": ue,
        "oe": oe,
        "ue_imf": ue_imf,
        "img12_flow": img12_flow,
        "img21_flow": img21_flow,
        "src_to_ref": src_to_ref,
        "occ_mask": occ_mask,
        "soft_mask": soft_mask,
    }


@torch.no_grad()
def run_val(
    raft: RAFT,
    coarse: CoarseAffineAlignNet | None,
    loader: DataLoader,
    criterion: FlowFineTuneLoss,
    device: torch.device,
    coarse_infer_size: int | None,
    raft_iters: int,
    soft_mask_beta: float,
    use_amp: bool,
) -> dict[str, float]:
    raft.eval()
    meter = {k: 0.0 for k in ["loss", "loss_struct", "loss_edge", "loss_fb", "loss_smooth"]}
    count = 0
    for batch in loader:
        ue = batch["ue"].to(device, non_blocking=True)
        oe = batch["oe"].to(device, non_blocking=True)
        out = prealign_forward(
            raft, coarse, ue, oe, coarse_infer_size, raft_iters, soft_mask_beta, use_amp
        )
        loss, metrics = criterion(
            src_to_ref=out["src_to_ref"],
            ref=oe,
            flow12=out["img12_flow"],
            flow21=out["img21_flow"],
            soft_mask=out["soft_mask"],
            ue_for_smooth=out["ue_imf"],
            oe_for_smooth=oe,
        )
        bs = ue.shape[0]
        count += bs
        for k in meter:
            meter[k] += float(metrics[k]) * bs
    for k in meter:
        meter[k] /= max(count, 1)
    raft.train()
    return meter


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--train_root", type=str, required=True)
    parser.add_argument("--val_root", type=str, default="")
    parser.add_argument("--crop_size", type=int, default=512)

    parser.add_argument("--raft_ckpt", type=str, required=True)
    parser.add_argument("--coarse_ckpt", type=str, default="")
    parser.add_argument("--coarse_base", type=int, default=32)
    parser.add_argument("--coarse_infer_size", type=int, default=384, help="0: full-res coarse (slower); else low-res theta + full-res warp")
    parser.add_argument("--save_path", type=str, default="ckpts/raft_exposure_ft.pt")

    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="IMF is B=1-only in repo; default 1. Use >1 only if you replace imf_batched with a vectorized IMF.",
    )
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--freeze_bn", action="store_true", help="Call RAFT.freeze_bn() (recommended for small-batch FT)")

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=10)

    parser.add_argument("--raft_iters", type=int, default=12)
    parser.add_argument("--soft_mask_beta", type=float, default=10.0)

    parser.add_argument("--w_struct", type=float, default=1.0)
    parser.add_argument("--w_edge", type=float, default=0.5)
    parser.add_argument("--w_fb", type=float, default=0.2)
    parser.add_argument("--w_smooth", type=float, default=0.05)

    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--val_every", type=int, default=4000)
    args = parser.parse_args()

    if args.device != "cuda":
        raise RuntimeError("train_raft_exposure_ft requires CUDA because IMF() uses hard-coded .cuda().")

    seed_everything(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    coarse_infer = args.coarse_infer_size if args.coarse_infer_size > 0 else None

    train_set = RealUEOEDataset(args.train_root, crop_size=args.crop_size, random_crop=True)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    val_loader = None
    if args.val_root:
        val_set = RealUEOEDataset(args.val_root, crop_size=args.crop_size, random_crop=False)
        nw = max(1, args.num_workers // 2)
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=nw,
            drop_last=False,
            pin_memory=True,
            persistent_workers=nw > 0,
            prefetch_factor=args.prefetch_factor if nw > 0 else None,
        )

    coarse = build_coarse(args.coarse_ckpt, args.coarse_base, device)
    raft = build_raft(args.raft_ckpt, device)
    raft.train()
    if args.freeze_bn:
        raft.freeze_bn()

    optimizer = torch.optim.AdamW(raft.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = bool(args.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = FlowFineTuneLoss(
        w_struct=args.w_struct,
        w_edge=args.w_edge,
        w_fb=args.w_fb,
        w_smooth=args.w_smooth,
    )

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

        ue = batch["ue"].to(device, non_blocking=True)
        oe = batch["oe"].to(device, non_blocking=True)

        out = prealign_forward(
            raft, coarse, ue, oe, coarse_infer, args.raft_iters, args.soft_mask_beta, use_amp
        )
        loss, metrics = criterion(
            src_to_ref=out["src_to_ref"],
            ref=oe,
            flow12=out["img12_flow"],
            flow21=out["img21_flow"],
            soft_mask=out["soft_mask"],
            ue_for_smooth=out["ue_imf"],
            oe_for_smooth=oe,
        )

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update(0.0)
            pbar.set_description("loss=nan (skip)")
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raft.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        pbar.update(1)
        if args.log_every > 0 and (step % args.log_every == 0 or step == 1):
            pbar.set_description(
                f"loss={float(metrics['loss']):.4f} "
                f"struct={float(metrics['loss_struct']):.4f} "
                f"edge={float(metrics['loss_edge']):.4f} "
                f"fb={float(metrics['loss_fb']):.4f}"
            )

        if args.save_every > 0 and step % args.save_every == 0:
            save_ckpt(args.save_path, raft, optimizer, step, best_val)
            latest = os.path.splitext(args.save_path)[0] + f"_step{step}.pt"
            save_ckpt(latest, raft, optimizer, step, best_val)

        if val_loader is not None and args.val_every > 0 and step % args.val_every == 0:
            val_metrics = run_val(
                raft,
                coarse,
                val_loader,
                criterion,
                device,
                coarse_infer,
                args.raft_iters,
                args.soft_mask_beta,
                use_amp,
            )
            print("\n[VAL] " + " ".join(f"{k}={v:.6f}" for k, v in val_metrics.items()))
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_path = os.path.splitext(args.save_path)[0] + "_best.pt"
                save_ckpt(best_path, raft, optimizer, step, best_val)
                print(f"[VAL] saved best to {best_path}")

    pbar.close()
    save_ckpt(args.save_path, raft, optimizer, step, best_val)
    print(f"saved final checkpoint to {args.save_path}")


if __name__ == "__main__":
    main()
