from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _group_norm(c: int) -> nn.GroupNorm:
    """
    Pick a GroupNorm group count that divides channels.
    """
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    # fallback (shouldn't happen for positive c)
    return nn.GroupNorm(1, c)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            _group_norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = ConvGNAct(ch, ch, 3, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            _group_norm(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class ExposureInvariantPreprocess(nn.Module):
    """
    Build a more exposure-robust input representation.

    Input:  RGB image in [0,1], shape (B,3,H,W)
    Output: feature-like image, shape (B,5,H,W)

    Channels:
      0: normalized luminance (instance-normalized)
      1: Sobel dx on luminance
      2: Sobel dy on luminance
      3: edge magnitude
      4: clipped luminance
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", kx)
        self.register_buffer("sobel_y", ky)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # luminance
        y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        # per-image normalization to reduce exposure bias
        mean = y.mean(dim=(2, 3), keepdim=True)
        std = y.std(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        y_norm = (y - mean) / std

        dx = F.conv2d(y_norm, self.sobel_x, padding=1)
        dy = F.conv2d(y_norm, self.sobel_y, padding=1)
        mag = torch.sqrt(dx * dx + dy * dy + self.eps)

        y_clip = y.clamp(0.0, 1.0)
        return torch.cat([y_norm, dx, dy, mag, y_clip], dim=1)


class AlignEncoder(nn.Module):
    def __init__(self, in_ch: int = 5, base: int = 32):
        super().__init__()
        c = base
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, c, 3, 1),
            ResidualBlock(c),
        )
        self.down1 = nn.Sequential(
            ConvGNAct(c, 2 * c, 3, 2),
            ResidualBlock(2 * c),
        )
        self.down2 = nn.Sequential(
            ConvGNAct(2 * c, 4 * c, 3, 2),
            ResidualBlock(4 * c),
        )
        self.down3 = nn.Sequential(
            ConvGNAct(4 * c, 8 * c, 3, 2),
            ResidualBlock(8 * c),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.stem(x)  # 1x
        f2 = self.down1(f1)  # 1/2
        f3 = self.down2(f2)  # 1/4
        f4 = self.down3(f3)  # 1/8
        return f2, f3, f4


class AffineHead(nn.Module):
    """
    Predict delta-theta from fused pair features.
    Output is 6 params, initialized near identity increment.
    """

    def __init__(self, in_ch: int, hidden: int = 256):
        super().__init__()
        mid = in_ch // 2
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, 1, 0, bias=False),
            _group_norm(mid),
            nn.SiLU(inplace=True),
            ResidualBlock(mid),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 6),
        )

        # initialize as zero-delta
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([fa, fb, (fa - fb).abs(), fa * fb], dim=1)
        fused = self.fuse(fused)
        return self.head(fused)


def theta_identity(batch: int, device, dtype) -> torch.Tensor:
    return torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).repeat(batch, 1, 1)


def theta_compose(theta_new: torch.Tensor, theta_old: torch.Tensor) -> torch.Tensor:
    """
    Compose two affine transforms in normalized grid coordinates.

    Both are (B,2,3), each maps output -> input for affine_grid/grid_sample usage.
    Result corresponds to applying theta_old first, then theta_new.
    """
    bsz = theta_new.shape[0]
    eye = torch.eye(3, device=theta_new.device, dtype=theta_new.dtype).unsqueeze(0).repeat(bsz, 1, 1)

    a = eye.clone()
    a[:, :2, :3] = theta_new

    b = eye.clone()
    b[:, :2, :3] = theta_old

    out = a @ b
    return out[:, :2, :3]


def delta_to_theta(delta: torch.Tensor) -> torch.Tensor:
    """
    Convert small 6D residual into affine theta around identity.
    delta shape: (B,6)
    """
    bsz = delta.shape[0]
    theta = theta_identity(bsz, delta.device, delta.dtype).clone()
    theta[:, 0, 0] += delta[:, 0]
    theta[:, 0, 1] += delta[:, 1]
    theta[:, 0, 2] += delta[:, 2]
    theta[:, 1, 0] += delta[:, 3]
    theta[:, 1, 1] += delta[:, 4]
    theta[:, 1, 2] += delta[:, 5]
    return theta


def warp_affine(
    img: torch.Tensor,
    theta: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    b, c, h, w = img.shape
    grid = F.affine_grid(theta, size=(b, c, h, w), align_corners=True)
    return F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=True)


@dataclass(frozen=True)
class CoarseAlignOutput:
    warped: torch.Tensor
    theta: torch.Tensor


class CoarseAffineAlignNet(nn.Module):
    """
    Exposure-robust coarse affine aligner for UE -> OE before RAFT.

    Notes:
    - This module needs training to become effective; with random init, theta stays identity.
    - Designed as low-DoF global alignment only (affine).
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.pre = ExposureInvariantPreprocess()
        self.encoder = AlignEncoder(in_ch=5, base=base)

        c = base
        self.head_1_8 = AffineHead(in_ch=4 * (8 * c), hidden=256)
        self.head_1_4 = AffineHead(in_ch=4 * (4 * c), hidden=192)

    def _encode(self, x: torch.Tensor):
        x = self.pre(x)
        return self.encoder(x)

    def forward(
        self,
        src: torch.Tensor,  # ue
        ref: torch.Tensor,  # oe
        return_theta_only: bool = False,
    ) -> CoarseAlignOutput | torch.Tensor:
        bsz = src.shape[0]
        theta = theta_identity(bsz, src.device, src.dtype)

        # stage 1: 1/8 coarse correction
        _, _, src_1_8 = self._encode(src)
        _, _, ref_1_8 = self._encode(ref)
        theta = theta_compose(delta_to_theta(self.head_1_8(src_1_8, ref_1_8)), theta)
        src_warp = warp_affine(src, theta)

        # stage 2: 1/4 refinement
        _, src_1_4, _ = self._encode(src_warp)
        _, ref_1_4, _ = self._encode(ref)
        theta = theta_compose(delta_to_theta(self.head_1_4(src_1_4, ref_1_4)), theta)

        if return_theta_only:
            return theta

        warped = warp_affine(src, theta)
        return CoarseAlignOutput(warped=warped, theta=theta)


@torch.no_grad()
def load_coarse_affine_align_from_ckpt(
    ckpt_path: str,
    device: str = "cuda",
    base: int = 32,
) -> CoarseAffineAlignNet:
    """
    Load a CoarseAffineAlignNet checkpoint saved as a plain state_dict or dict with 'state_dict'.
    """
    net = CoarseAffineAlignNet(base=base).to(device)
    obj = torch.load(ckpt_path, map_location="cpu")
    state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    net.load_state_dict(state, strict=True)
    net.eval()
    return net

