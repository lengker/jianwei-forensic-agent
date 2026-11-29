"""FAS-Net: Dual-Branch Spatial-Frequency Artefact Segmentation Network.

Implements Proposal Method 1.1 (Frequency-domain Artefact Segmentation):
  F_spec = Conv1x1([F_FFT(I) || F_DWT(I) || F_DCT(I)])
  F_fuse = SpatialResNetSRM(I) (+) CrossAttention(F_spatial, F_spec)
  L_total = L_BCE(M, Y) + lambda_1 * L_Dice(M, Y) + lambda_2 * L_Edge(Sobel(M), Sobel(Y)) + lambda_3 * L_Cls

Designed for pixel-level tampering localization (Splicing, Copy-Move, AIGC Inpainting)
and robustness under JPEG re-compression (Q40-Q95) and geometric scaling.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


def _build_srm_kernels() -> torch.Tensor:
    """Build 12 canonical SRM high-pass residual 5x5 kernels applied across RGB -> 12ch."""
    q = [4.0, 12.0, 2.0]
    f1 = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / q[0]
    f2 = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32) / q[1]
    f3_h = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / q[2]
    f3_v = f3_h.T.copy()
    f3_d1 = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, -2, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / q[2]
    f3_d2 = np.fliplr(f3_d1).copy()
    edge3_h = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / 4.0
    edge3_v = edge3_h.T.copy()
    third_h = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [-1, 3, -3, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / 3.0
    third_v = third_h.T.copy()
    base = [f1, f2, f3_h, f3_v, f3_d1, f3_d2, edge3_h, edge3_v, third_h, third_v]
    # 10 luminance/RGB shared + 2 cross-channel color residual filters = 12 filters
    kernels = np.zeros((12, 3, 5, 5), dtype=np.float32)
    weights_rgb = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for i, k2d in enumerate(base):
        for c in range(3):
            kernels[i, c] = k2d * weights_rgb[c]
    # Chrominance inconsistency filters (R-G and B-G Laplacian)
    kernels[10, 0] = f1
    kernels[10, 1] = -f1
    kernels[11, 2] = f1
    kernels[11, 1] = -f1
    return torch.from_numpy(kernels)


def _build_haar_kernels() -> torch.Tensor:
    """2D Haar wavelet filters (LL, LH, HL, HH) for grayscale input -> (4, 1, 2, 2)."""
    h_lo = np.array([1.0, 1.0], dtype=np.float32) / math.sqrt(2.0)
    h_hi = np.array([1.0, -1.0], dtype=np.float32) / math.sqrt(2.0)
    ll = np.outer(h_lo, h_lo)
    lh = np.outer(h_lo, h_hi)
    hl = np.outer(h_hi, h_lo)
    hh = np.outer(h_hi, h_hi)
    return torch.from_numpy(np.stack([ll, lh, hl, hh], axis=0)[:, None, :, :])


def _build_dct8_kernels() -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal 8x8 DCT-II basis -> (64, 1, 8, 8) + frequency radius index (64,)."""
    n = 8
    basis_1d = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            basis_1d[k, x] = alpha * math.cos(math.pi * (2 * x + 1) * k / (2.0 * n))
    kernels = np.zeros((64, 1, 8, 8), dtype=np.float32)
    freq_idx = np.zeros((64,), dtype=np.int64)
    idx = 0
    for u in range(n):
        for v in range(n):
            kernels[idx, 0] = np.outer(basis_1d[u], basis_1d[v])
            freq_idx[idx] = u + v
            idx += 1
    return torch.from_numpy(kernels), torch.from_numpy(freq_idx)


class MultiSpectralExtractor(nn.Module):
    """Differentiable GPU extractor for FFT + 3-level DWT + 8x8 Block DCT features (Eq. 1)."""

    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        self.register_buffer("haar_weight", _build_haar_kernels(), persistent=False)
        dct_w, freq_idx = _build_dct8_kernels()
        self.register_buffer("dct_weight", dct_w, persistent=False)
        # Band masks for 64 DCT coefficients: low AC (1..3), mid AC (4..7), high AC (8..14)
        low_m = ((freq_idx >= 1) & (freq_idx <= 3)).float().view(1, 64, 1, 1)
        mid_m = ((freq_idx >= 4) & (freq_idx <= 7)).float().view(1, 64, 1, 1)
        hi_m = (freq_idx >= 8).float().view(1, 64, 1, 1)
        self.register_buffer("dct_low_m", low_m / low_m.sum().clamp_min(1.0), persistent=False)
        self.register_buffer("dct_mid_m", mid_m / mid_m.sum().clamp_min(1.0), persistent=False)
        self.register_buffer("dct_hi_m", hi_m / hi_m.sum().clamp_min(1.0), persistent=False)

        # FFT patch window (16x16 Hann window)
        win1d = torch.hann_window(16, periodic=False)
        win2d = torch.outer(win1d, win1d).view(1, 1, 16, 16)
        self.register_buffer("fft_win", win2d, persistent=False)

        # Raw spectral channels at H/4 x W/4:
        # FFT: 6 ch (low/mid/high log-mag + local z-deviation of each)
        # DWT: 9 ch (3 levels x 3 detail subbands |LH|, |HL|, |HH|)
        # DCT: 8 ch (low/mid/high AC log-energy + high/low ratio + z-deviations + chroma AC)
        # Total = 23 channels -> aligned via 1x1 conv (Eq. 1 C_1x1)
        self.align_1x1 = nn.Sequential(
            nn.Conv2d(23, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def _spatial_zscore(feat: torch.Tensor) -> torch.Tensor:
        """Per-sample, per-channel spatial deviation from mean/std (highlights local anomalies)."""
        mean = feat.mean(dim=(2, 3), keepdim=True)
        std = feat.std(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        return ((feat - mean) / std).clamp(-5.0, 5.0) / 5.0

    def _extract_fft(self, gray: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        # Unfold 16x16 patches with stride 8 -> (B, H/8, W/8, 16, 16)
        b, _, h, w = gray.shape
        pad_h = (16 - h % 8) % 8 + 8
        pad_w = (16 - w % 8) % 8 + 8
        gp = F.pad(gray, (0, pad_w, 0, pad_h), mode="reflect")
        patches = gp.unfold(2, 16, 8).unfold(3, 16, 8)  # (B, 1, gh, gw, 16, 16)
        gh, gw = patches.shape[2], patches.shape[3]
        win = self.fft_win.to(dtype=gray.dtype)
        p_win = patches.squeeze(1) * win.view(1, 1, 1, 16, 16)
        # rfft2 in fp32 for numerical stability
        spec = torch.fft.rfft2(p_win.float(), dim=(-2, -1))
        mag = torch.log1p(spec.abs())  # (B, gh, gw, 16, 9)
        low = mag[..., :4, :3].mean(dim=(-2, -1)).unsqueeze(1)
        mid = mag[..., 4:10, 2:6].mean(dim=(-2, -1)).unsqueeze(1)
        high = mag[..., 8:, 4:].mean(dim=(-2, -1)).unsqueeze(1)
        bands = torch.cat([low, mid, high], dim=1)  # (B, 3, gh, gw)
        bands_z = self._spatial_zscore(bands)
        out = torch.cat([bands, bands_z], dim=1).to(dtype=gray.dtype)
        return F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)

    def _extract_dwt(self, gray: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        w = self.haar_weight.to(dtype=gray.dtype)
        cur = gray
        details: List[torch.Tensor] = []
        for _ in range(3):
            if cur.shape[-2] % 2 != 0 or cur.shape[-1] % 2 != 0:
                cur = F.pad(cur, (0, cur.shape[-1] % 2, 0, cur.shape[-2] % 2), mode="reflect")
            sub = F.conv2d(cur, w, stride=2)  # (B, 4, H/2^l, W/2^l)
            cur = sub[:, 0:1]
            det = torch.log1p(sub[:, 1:4].abs() * 16.0)
            details.append(F.interpolate(det, size=target_hw, mode="bilinear", align_corners=False))
        return torch.cat(details, dim=1)  # (B, 9, th, tw)

    def _extract_dct(self, rgb: torch.Tensor, gray: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        w = self.dct_weight.to(dtype=gray.dtype)
        b, _, h, width = gray.shape
        ph = (8 - h % 8) % 8
        pw = (8 - width % 8) % 8
        gp = F.pad(gray * 255.0 - 128.0, (0, pw, 0, ph), mode="replicate")
        coef = F.conv2d(gp, w, stride=8).abs()  # (B, 64, H/8, W/8)
        e_low = torch.log1p((coef * self.dct_low_m.to(coef.dtype)).sum(dim=1, keepdim=True))
        e_mid = torch.log1p((coef * self.dct_mid_m.to(coef.dtype)).sum(dim=1, keepdim=True))
        e_hi = torch.log1p((coef * self.dct_hi_m.to(coef.dtype)).sum(dim=1, keepdim=True))
        ratio = e_hi / (e_low + 0.25)

        # Chroma Cb-Cr DCT AC energy (crucial for splicing where chroma subsampling 4:2:0 vs 4:4:4 differs!)
        cb = -0.1687 * rgb[:, 0:1] - 0.3313 * rgb[:, 1:2] + 0.5 * rgb[:, 2:3]
        cbp = F.pad(cb * 255.0, (0, pw, 0, ph), mode="replicate")
        c_coef = F.conv2d(cbp, w, stride=8).abs()
        c_ac = torch.log1p((c_coef * (self.dct_mid_m + self.dct_hi_m).to(c_coef.dtype)).sum(dim=1, keepdim=True))

        raw = torch.cat([e_low, e_mid, e_hi, ratio, c_ac], dim=1)  # 5 ch
        z = self._spatial_zscore(torch.cat([e_mid, e_hi, c_ac], dim=1))  # 3 ch
        out = torch.cat([raw, z], dim=1)  # 8 ch
        return F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        th, tw = max(4, rgb.shape[2] // 4), max(4, rgb.shape[3] // 4)
        f_fft = self._extract_fft(gray, (th, tw))
        f_dwt = self._extract_dwt(gray, (th, tw))
        f_dct = self._extract_dct(rgb, gray, (th, tw))
        spec_cat = torch.cat([f_fft, f_dwt, f_dct], dim=1)
        return self.align_1x1(spec_cat)


class SpatialFrequencyCrossGate(nn.Module):
    """Cross-attention gating between spatial features and multi-spectral features."""

    def __init__(self, sp_ch: int, spec_ch: int, out_ch: int) -> None:
        super().__init__()
        self.sp_proj = nn.Sequential(
            nn.Conv2d(sp_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.spec_proj = nn.Sequential(
            nn.Conv2d(spec_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        # Spatial attention map derived jointly from spatial & spectral cues
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.GELU(),
            nn.Conv2d(out_ch // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Channel SE recalibration
        self.chan_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch * 2, out_ch // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(out_ch // 2, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, f_sp: torch.Tensor, f_spec: torch.Tensor) -> torch.Tensor:
        if f_spec.shape[-2:] != f_sp.shape[-2:]:
            f_spec = F.interpolate(f_spec, size=f_sp.shape[-2:], mode="bilinear", align_corners=False)
        sp = self.sp_proj(f_sp)
        sc = self.spec_proj(f_spec)
        cat = torch.cat([sp, sc], dim=1)
        s_gate = self.spatial_attn(cat)
        c_gate = self.chan_attn(cat)
        fused = self.fuse_conv(cat) * c_gate
        return sp + fused * (0.5 + 0.5 * s_gate)


class FASNet(nn.Module):
    """Dual-Branch Spatial-Frequency Artefact Segmentation Network."""

    def __init__(self, pretrained_backbone: bool = True, decoder_dim: int = 128) -> None:
        super().__init__()
        # 1. Fixed SRM forensic residual stem + learnable Bayar-like residual conv
        self.register_buffer("srm_weight", _build_srm_kernels(), persistent=False)
        self.srm_stem = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        # 2. Pretrained ResNet-50 spatial backbone (uses local torch cache automatically)
        backbone = self._load_resnet50(pretrained_backbone)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 256, H/4
        self.layer2 = backbone.layer2  # 512, H/8
        self.layer3 = backbone.layer3  # 1024, H/16
        self.layer4 = backbone.layer4  # 2048, H/32

        # Inject SRM residual into C1 before layer1
        self.srm_inject = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # 3. Multi-Spectral Branch (FFT + DWT + DCT) + Pyramid Downsamplers
        self.spec_extractor = MultiSpectralExtractor(out_channels=96)
        self.spec_down2 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.spec_down3 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.spec_down4 = nn.Sequential(
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # 4. Spatial-Frequency Cross-Attention Gates at 4 pyramid scales
        self.gate1 = SpatialFrequencyCrossGate(256, 96, decoder_dim)
        self.gate2 = SpatialFrequencyCrossGate(512, 128, decoder_dim)
        self.gate3 = SpatialFrequencyCrossGate(1024, 192, decoder_dim)
        self.gate4 = SpatialFrequencyCrossGate(2048, 256, decoder_dim)

        # 5. Progressive Feature Pyramid Decoder + Sobel Edge Supervision
        self.smooth3 = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.GELU(),
        )
        self.smooth2 = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.GELU(),
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.GELU(),
        )

        self.edge_head = nn.Sequential(
            nn.Conv2d(decoder_dim, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(decoder_dim * 4 + 1, decoder_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.GELU(),
            nn.Conv2d(decoder_dim, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

        # 6. Global + Mask-Guided Image-Level Tampering Classifier
        # Combines global avg/max of p4, mask-weighted foreground/background contrast, and mask statistics
        self.cls_head = nn.Sequential(
            nn.Linear(decoder_dim * 3 + 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _load_resnet50(pretrained: bool) -> nn.Module:
        if not pretrained:
            return resnet50(weights=None)
        root = Path(__file__).resolve().parents[2]
        local_ckpt = root / ".cache" / "torch" / "hub" / "checkpoints" / "resnet50-19c8e357.pth"
        if not local_ckpt.exists():
            cands = list((root / ".cache" / "torch").rglob("resnet50*.pth"))
            if cands:
                local_ckpt = cands[0]
        if local_ckpt.exists():
            m = resnet50(weights=None)
            state = torch.load(str(local_ckpt), map_location="cpu")
            m.load_state_dict(state, strict=False)
            return m
        try:
            from torchvision.models import ResNet50_Weights
            return resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        except Exception:
            return resnet50(weights=None)

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            rgb: float tensor in [0, 1] of shape (B, 3, H, W).
        Returns:
            dict with ``mask_logits`` (B,1,H,W), ``edge_logits`` (B,1,H,W), ``cls_logit`` (B,1).
        """
        orig_hw = (rgb.shape[2], rgb.shape[3])

        # SRM residual branch (truncate to [-3, 3] per Fridrich & Kodovsky)
        srm_w = self.srm_weight.to(dtype=rgb.dtype)
        srm_res = F.conv2d(rgb * 2.0 - 1.0, srm_w, padding=2).clamp(-3.0, 3.0)
        f_srm = self.srm_stem(srm_res)  # (B, 64, H/4, W/4)

        # Spatial ResNet-50 branch
        x = (rgb - self.img_mean.to(rgb.dtype)) / self.img_std.to(rgb.dtype)
        x0 = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # (B, 64, H/4, W/4)
        if f_srm.shape[-2:] != x0.shape[-2:]:
            f_srm = F.interpolate(f_srm, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        x0 = self.srm_inject(torch.cat([x0, f_srm], dim=1))

        c1 = self.layer1(x0)  # (B, 256, H/4)
        c2 = self.layer2(c1)  # (B, 512, H/8)
        c3 = self.layer3(c2)  # (B, 1024, H/16)
        c4 = self.layer4(c3)  # (B, 2048, H/32)

        # Multi-Spectral pyramid
        s1 = self.spec_extractor(rgb)  # (B, 96, H/4)
        s2 = self.spec_down2(s1)       # (B, 128, H/8)
        s3 = self.spec_down3(s2)       # (B, 192, H/16)
        s4 = self.spec_down4(s3)       # (B, 256, H/32)

        # Cross-attention fusion
        g4 = self.gate4(c4, s4)
        g3 = self.gate3(c3, s3)
        g2 = self.gate2(c2, s2)
        g1 = self.gate1(c1, s1)

        # Top-down FPN refinement
        p4 = g4
        p3 = self.smooth3(g3 + F.interpolate(p4, size=g3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(g2 + F.interpolate(p3, size=g2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(g1 + F.interpolate(p2, size=g1.shape[-2:], mode="bilinear", align_corners=False))

        edge_low = self.edge_head(p1)  # (B, 1, H/4, W/4)
        edge_prob = torch.sigmoid(edge_low)

        h4 = p1.shape[-2:]
        cat_fpn = torch.cat([
            p1,
            F.interpolate(p2, size=h4, mode="bilinear", align_corners=False),
            F.interpolate(p3, size=h4, mode="bilinear", align_corners=False),
            F.interpolate(p4, size=h4, mode="bilinear", align_corners=False),
            edge_prob,
        ], dim=1)
        mask_low = self.mask_head(cat_fpn)  # (B, 1, H/4, W/4)

        mask_logits = F.interpolate(mask_low, size=orig_hw, mode="bilinear", align_corners=False)
        edge_logits = F.interpolate(edge_low, size=orig_hw, mode="bilinear", align_corners=False)

        # Mask-guided foreground vs background contrast + global pooled features for classification
        m_prob = torch.sigmoid(mask_low)  # (B, 1, H/4, W/4)
        fg_w = m_prob / (m_prob.sum(dim=(2, 3), keepdim=True) + 1e-4)
        bg_w = (1.0 - m_prob) / ((1.0 - m_prob).sum(dim=(2, 3), keepdim=True) + 1e-4)
        f_fg = (p1 * fg_w).sum(dim=(2, 3))
        f_bg = (p1 * bg_w).sum(dim=(2, 3))
        f_contrast = (f_fg - f_bg).abs()
        f_glob_avg = F.adaptive_avg_pool2d(p4, 1).flatten(1)
        f_glob_max = F.adaptive_max_pool2d(p4, 1).flatten(1)

        flat_m = m_prob.flatten(1)
        k1 = max(1, flat_m.shape[1] // 100)   # top 1%
        k5 = max(1, flat_m.shape[1] // 20)    # top 5%
        top1 = torch.topk(flat_m, k1, dim=1).values.mean(dim=1, keepdim=True)
        top5 = torch.topk(flat_m, k5, dim=1).values.mean(dim=1, keepdim=True)
        m_max = flat_m.max(dim=1, keepdim=True).values
        m_mean = flat_m.mean(dim=1, keepdim=True)
        m_std = flat_m.std(dim=1, keepdim=True)
        e_top = torch.topk(edge_prob.flatten(1), k5, dim=1).values.mean(dim=1, keepdim=True)
        stats = torch.cat([m_max, top1, top5, m_mean, m_std, e_top], dim=1)

        cls_in = torch.cat([f_glob_avg, f_glob_max, f_contrast, stats], dim=1)
        cls_logit = self.cls_head(cls_in)

        return {
            "mask_logits": mask_logits,
            "edge_logits": edge_logits,
            "cls_logit": cls_logit,
        }


def compute_sobel_edges(mask_gt: torch.Tensor) -> torch.Tensor:
    """Extract binary boundary target from ground-truth mask (B, 1, H, W)."""
    dilated = F.max_pool2d(mask_gt, kernel_size=5, stride=1, padding=2)
    eroded = -F.max_pool2d(-mask_gt, kernel_size=5, stride=1, padding=2)
    return (dilated - eroded).clamp(0.0, 1.0)


class FASCompositeLoss(nn.Module):
    """Proposal Eq. 2: BCE + Dice (on tampered samples) + Sobel Edge + Image-Level Cls."""

    def __init__(
        self,
        lambda_dice: float = 1.0,
        lambda_edge: float = 0.6,
        lambda_cls: float = 0.8,
    ) -> None:
        super().__init__()
        self.lambda_dice = lambda_dice
        self.lambda_edge = lambda_edge
        self.lambda_cls = lambda_cls

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        mask_gt: torch.Tensor,
        label_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        mask_logits = outputs["mask_logits"].float()
        edge_logits = outputs["edge_logits"].float()
        cls_logit = outputs["cls_logit"].float().view(-1)
        mask_gt = mask_gt.float()
        label_gt = label_gt.float().view(-1)

        # 1. Pixel BCE (pos-weighted slightly since tampered area is often 2-20% of image)
        pos_w = torch.tensor([3.0], device=mask_logits.device)
        loss_bce = F.binary_cross_entropy_with_logits(mask_logits, mask_gt, pos_weight=pos_w)

        # 2. Soft Dice loss on positive (tampered) samples + false-positive area penalty on authentic
        probs = torch.sigmoid(mask_logits)
        inter = (probs * mask_gt).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3)) + 1.0
        dice_per = 1.0 - (2.0 * inter + 1.0) / denom
        is_pos = label_gt > 0.5
        if is_pos.any():
            loss_dice = dice_per[is_pos].mean()
        else:
            loss_dice = probs.mean() * 0.1
        if (~is_pos).any():
            # Penalize false-positive spikes on authentic images (crucial for FA <= 1%!)
            auth_probs = probs[~is_pos].flatten(1)
            k_top = max(1, auth_probs.shape[1] // 100)
            loss_auth_fp = torch.topk(auth_probs, k_top, dim=1).values.mean()
            loss_dice = loss_dice + 0.5 * loss_auth_fp

        # 3. Sobel Edge loss
        edge_gt = compute_sobel_edges(mask_gt)
        edge_pw = torch.tensor([5.0], device=edge_logits.device)
        loss_edge = F.binary_cross_entropy_with_logits(edge_logits, edge_gt, pos_weight=edge_pw)

        # 4. Image-level classification BCE
        loss_cls = F.binary_cross_entropy_with_logits(cls_logit, label_gt)

        total = (
            loss_bce
            + self.lambda_dice * loss_dice
            + self.lambda_edge * loss_edge
            + self.lambda_cls * loss_cls
        )
        return total, {
            "bce": float(loss_bce.item()),
            "dice": float(loss_dice.item()),
            "edge": float(loss_edge.item()),
            "cls": float(loss_cls.item()),
            "total": float(total.item()),
        }
