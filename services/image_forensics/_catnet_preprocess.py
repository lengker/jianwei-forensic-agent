"""CAT-Net JPEG-domain tensors: RGB + DCTvol + qtable.

Prefers ``jpegio`` for true JPEG coefficients; falls back to an 8×8 block-DCT
of the Y channel with a standard quantisation table so the adapter can still
load and evaluate when jpegio is unavailable (Windows build often fails).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple  # noqa: F401 — Optional used below

import numpy as np

# Standard JPEG luminance quantisation table (quality=50 baseline scaled).
_JPEG_LUMA_Q50 = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def jpegio_available() -> bool:
    try:
        import jpegio  # noqa: F401

        return True
    except Exception:
        return False


def jpeglib_available() -> bool:
    try:
        import jpeglib  # noqa: F401

        return True
    except Exception:
        return False


def _scale_qtable(base: np.ndarray, quality: int) -> np.ndarray:
    q = int(np.clip(quality, 1, 100))
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - q * 2
    table = np.floor((base * scale + 50) / 100)
    return np.clip(table, 1, 255).astype(np.float64)


def _block_dct_y(y: np.ndarray) -> np.ndarray:
    """Integer-ish 8×8 block DCT of a single-channel image (H,W), padded to 8."""
    from scipy.fftpack import dct

    h, w = y.shape
    H = int(np.ceil(h / 8) * 8)
    W = int(np.ceil(w / 8) * 8)
    pad = np.zeros((H, W), dtype=np.float64)
    pad[:h, :w] = y.astype(np.float64) - 128.0
    out = np.zeros_like(pad)
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = pad[i : i + 8, j : j + 8]
            out[i : i + 8, j : j + 8] = dct(dct(block.T, norm="ortho").T, norm="ortho")
    return out


def _read_jpeg_dct_jpegio(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    import jpegio

    jpeg = jpegio.read(str(path))
    coef = jpeg.coef_arrays[0].astype(np.float64)  # Y
    qtable = jpeg.quant_tables[jpeg.comp_info[0].quant_tbl_no].astype(np.float64)
    return coef, qtable


def _read_jpeg_dct_jpeglib(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read Y DCT coeffs + luma q-table via ``jpeglib`` (has Windows wheels)."""
    import jpeglib

    im = jpeglib.read_dct(str(path))
    # Y is typically (H/8, W/8, 8, 8); flatten spatial×block → (H, W).
    y = np.asarray(im.Y, dtype=np.float64)
    if y.ndim == 4:
        h8, w8, _, _ = y.shape
        coef = y.transpose(0, 2, 1, 3).reshape(h8 * 8, w8 * 8)
    elif y.ndim == 2:
        coef = y
    else:
        raise ValueError(f"unexpected jpeglib Y shape {y.shape}")
    qt = getattr(im, "qt", None)
    if qt is None:
        raise RuntimeError("jpeglib: no quantisation tables on DCT read")
    qt_arr = np.asarray(qt, dtype=np.float64)
    # Prefer the luma table index from quant_tbl_no[0] when present.
    tbl_no = getattr(im, "quant_tbl_no", None)
    luma_idx = int(np.asarray(tbl_no).reshape(-1)[0]) if tbl_no is not None else 0
    if qt_arr.ndim == 3:
        qtable = qt_arr[min(luma_idx, qt_arr.shape[0] - 1)]
    else:
        qtable = qt_arr.reshape(8, 8)
    return coef, qtable


def _ensure_jpeg_path(
    image: np.ndarray,
    *,
    source_path: Optional[str],
    quality: int,
) -> Tuple[Path, bool]:
    """Return a JPEG path; ``ephemeral=True`` if we wrote a temp file.

    Eval derived ``jpeg_qNN`` rows are often PNG containers of JPEG-degraded
    pixels — re-encode so DCT-domain operators see a real bitstream.
    """
    if source_path:
        p = Path(source_path)
        if p.exists() and p.suffix.lower() in {".jpg", ".jpeg"}:
            return p, False
    from PIL import Image

    rgb = np.asarray(image)
    if rgb.dtype != np.uint8:
        if float(rgb.max()) <= 1.5:
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        else:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp.close()
    Image.fromarray(rgb).save(tmp.name, format="JPEG", quality=int(quality), subsampling=0)
    return Path(tmp.name), True


def _fit_canvas(arr: np.ndarray, *, max_side: int, fill: float = 0.0) -> np.ndarray:
    """Pad to 8-aligned size; only downscale when longer side exceeds ``max_side``.

    Padding a small JPEG up to a fixed 512×512 square dilutes the DCT volume
    with artificial zeros and collapses CAT-Net discrimination (smoke mean_p1
    auth≈forg≈0.42). Prefer native resolution like upstream ``infer.py``.
    """
    h, w = arr.shape[:2]
    scale = 1.0
    longer = max(h, w)
    if longer > max_side:
        scale = max_side / float(longer)
    nh = int(np.ceil(h * scale / 8) * 8)
    nw = int(np.ceil(w * scale / 8) * 8)
    nh = max(nh, 8)
    nw = max(nw, 8)
    if scale < 1.0 - 1e-9:
        import cv2

        arr = cv2.resize(
            arr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_LINEAR if arr.ndim == 3 else cv2.INTER_NEAREST,
        )
        h, w = arr.shape[:2]
    if arr.ndim == 2:
        canvas = np.full((nh, nw), fill, dtype=arr.dtype)
        canvas[:h, :w] = arr
    else:
        canvas = np.full((nh, nw, arr.shape[2]), fill, dtype=arr.dtype)
        canvas[:h, :w] = arr
    return canvas


def build_catnet_inputs(
    image: np.ndarray,
    *,
    source_path: Optional[str] = None,
    input_size: int = 512,
    jpeg_quality: int = 90,
    dct_volume_bins: int = 20,
) -> Tuple[Any, Any, dict]:
    """Build ``(image_tensor[1,3+T,H,W], qtable[1,8,8], meta)`` for CAT-Net."""
    import torch

    max_side = int(input_size)
    assert max_side % 8 == 0

    jpeg_path, ephemeral = _ensure_jpeg_path(image, source_path=source_path, quality=jpeg_quality)
    meta: dict = {
        "jpeg_path": str(jpeg_path),
        "ephemeral_jpeg": ephemeral,
        "jpegio": False,
        "jpeglib": False,
    }
    coef: Optional[np.ndarray] = None
    qtable: Optional[np.ndarray] = None
    if jpeg_path.suffix.lower() in {".jpg", ".jpeg"}:
        if jpegio_available():
            try:
                coef, qtable = _read_jpeg_dct_jpegio(jpeg_path)
                meta["jpegio"] = True
            except Exception as exc:
                meta["jpegio_error"] = str(exc)
        if coef is None and jpeglib_available():
            try:
                coef, qtable = _read_jpeg_dct_jpeglib(jpeg_path)
                meta["jpeglib"] = True
            except Exception as exc:
                meta["jpeglib_error"] = str(exc)
    if coef is None or qtable is None:
        # Last-resort: Y-channel block DCT + scaled standard q-table.
        from PIL import Image

        rgb_u8 = np.array(Image.open(jpeg_path).convert("RGB"))
        y = (
            0.299 * rgb_u8[:, :, 0]
            + 0.587 * rgb_u8[:, :, 1]
            + 0.114 * rgb_u8[:, :, 2]
        )
        raw_coef = _block_dct_y(y)
        qtable = _scale_qtable(_JPEG_LUMA_Q50, jpeg_quality)
        th, tw = raw_coef.shape[0] // 8, raw_coef.shape[1] // 8
        q_full = np.tile(qtable, (th, tw))
        coef = np.round(raw_coef / np.maximum(q_full, 1.0)).astype(np.float64)
        meta["fallback"] = "block_dct_y"

    from PIL import Image as PILImage

    rgb = np.array(PILImage.open(jpeg_path).convert("RGB"))
    # Keep RGB / DCT spatially locked: resize flag from RGB dims, apply same to coef.
    h0, w0 = rgb.shape[:2]
    rgb = _fit_canvas(rgb, max_side=max_side, fill=127.5)
    # Mirror the same geometric transform for DCT coeffs (nearest for discrete bins).
    coef = coef.astype(np.float64)
    if coef.shape[:2] != (h0, w0):
        # Rare chroma-size mismatch — force spatial match before fit.
        import cv2

        coef = cv2.resize(coef, (w0, h0), interpolation=cv2.INTER_NEAREST)
    coef = _fit_canvas(coef, max_side=max_side, fill=0.0)
    if coef.shape[:2] != rgb.shape[:2]:
        import cv2

        coef = cv2.resize(coef, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    H, W = rgb.shape[:2]
    t_rgb = (torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float32) - 127.5) / 127.5

    T = int(dct_volume_bins)
    t_dct = torch.zeros((T + 1, H, W), dtype=torch.float32)
    coef_t = torch.tensor(coef, dtype=torch.float32)
    t_dct[0] = (coef_t == 0).float()
    for i in range(1, T):
        t_dct[i] = ((coef_t == i) | (coef_t == -i)).float()
    t_dct[T] = ((coef_t >= T) | (coef_t <= -T)).float()

    image_tensor = torch.cat([t_rgb, t_dct], dim=0).unsqueeze(0)  # [1, 3+T, H, W]
    # Upstream dataset returns qtables[:DCT_channels] → [1, 8, 8]; DataLoader → [B,1,8,8].
    q_tensor = torch.tensor(qtable, dtype=torch.float32).view(1, 1, 8, 8)
    meta["spatial"] = [H, W]

    if ephemeral:
        try:
            jpeg_path.unlink(missing_ok=True)
        except OSError:
            pass
    return image_tensor, q_tensor, meta
