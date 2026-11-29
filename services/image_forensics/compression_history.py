"""Compression / resampling history — a *conditioning* operator.

Why this operator exists
------------------------
The robustness sweep showed the two surviving localisers degrade exactly when the
input has been re-encoded or rescaled (TruFor EER 0.091 clean → 0.259 at JPEG q50;
MVSS 0.083 → 0.203). Those models are not broken; they were trained on a
different compression distribution. The honest fix is not to re-tune the
networks, it is to **measure what happened to the file** and let the fusion stage
condition on it.

So this operator does not vote. It reports a quality profile:

* ``container``      — real JPEG quantization tables (read from the file, no model);
* ``ghost_*``        — JPEG-ghost curve: per-block re-quantisation error over a
                       quality sweep. A second local minimum at a different
                       quality is the classic double-compression cue;
* ``resample_*``     — second-derivative periodicity (Popescu–Farid style), gives
                       a resampling factor and its strength;
* ``cfa_*``          — demosaicing residue: real camera captures carry a CFA
                       pattern, generated/re-encoded ones usually do not;
* ``inconsistency``  — spatial dispersion of the per-block best ghost quality,
                       i.e. "part of this image has a different compression
                       history than the rest".

The single ``fake_score`` is kept for display and for a future weak-evidence
role; with ``role="conditioning"`` it is deliberately excluded from fusion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

# IJG standard luminance quantization table (quality 50).
_STD_LUMA = np.array(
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

QUALITY_SWEEP: Tuple[int, ...] = (
    25,
    30,
    35,
    40,
    45,
    50,
    55,
    60,
    65,
    70,
    75,
    80,
    85,
    90,
    95,
)


def ijg_table(quality: int) -> np.ndarray:
    """The standard IJG luminance table for a given quality (1..100)."""
    q = float(max(1, min(100, quality)))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    table = np.floor((_STD_LUMA * scale + 50.0) / 100.0)
    return np.clip(table, 1, 255)


def quality_from_table(table: np.ndarray) -> float:
    """Nearest IJG quality for an observed luminance quantization table."""
    table = np.asarray(table, dtype=np.float64)
    if table.shape != (8, 8):
        return -1.0
    best_q, best_err = -1.0, float("inf")
    for quality in range(1, 101):
        err = float(np.abs(ijg_table(quality) - table).mean())
        if err < best_err:
            best_q, best_err = float(quality), err
    return best_q


def _dct_blocks(gray: np.ndarray) -> np.ndarray:
    """8×8 block DCT-II of a grayscale image. Returns (rows, cols, 8, 8)."""
    h, w = gray.shape
    h8, w8 = h // 8, w // 8
    if h8 == 0 or w8 == 0:
        return np.zeros((0, 0, 8, 8), dtype=np.float64)
    blocks = (
        gray[: h8 * 8, : w8 * 8]
        .reshape(h8, 8, w8, 8)
        .transpose(0, 2, 1, 3)
        .astype(np.float64)
    )
    basis = _dct_basis()
    # C = B · X · Bᵀ for every block (matmul broadcasts over the leading axes).
    coef = np.matmul(np.matmul(basis, blocks), basis.T)
    return coef.reshape(h8, w8, 8, 8)


_DCT_BASIS: Optional[np.ndarray] = None


def _dct_basis() -> np.ndarray:
    """Orthonormal DCT-II basis (8×8) so that C = B · X · Bᵀ."""
    global _DCT_BASIS
    if _DCT_BASIS is None:
        n = 8
        k = np.arange(n)[:, None]
        x = np.arange(n)[None, :]
        basis = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
        basis[0, :] = basis[0, :] / np.sqrt(2.0)
        _DCT_BASIS = basis
    return _DCT_BASIS


class CompressionHistoryAdapter(HeuristicAdapter):
    """Measures the compression/resampling history of an image."""

    name = "compression"
    modality = Modality.IMAGE
    default_backend = "heuristic"
    #: Conditioning operators describe the input instead of voting on it.
    role = "conditioning"

    # ------------------------------------------------------------------ #
    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image = payload.get("image")
        if image is None:
            raise ValueError("compression adapter requires 'image'")

        rgb = np.asarray(image, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError("compression adapter expects an RGB image")
        gray = rgb.mean(axis=2)

        container = self._container_profile(payload)
        ghost = self._ghost_profile(rgb)
        resample = self._resampling_profile(gray)
        cfa = self._cfa_profile(rgb)

        # Per-block best ghost quality -> how inhomogeneous the history is.
        inconsistency, q_spread = self._inconsistency(ghost["block_best_q"])

        # F-3: block-level ghost anomaly map (orthogonal to TruFor mask).
        local_stats, anomaly_uris = self._emit_local_ghost(
            ghost, rgb.shape[:2], payload
        )

        # A second ghost minimum at a clearly different quality is the classic
        # double-compression cue; only accept it when it is separated from the
        # global minimum, otherwise it is just curve noise.
        double = ghost["double_compression_score"]

        quality = container.get("quality_estimate", -1.0)
        quality_source = "container" if container.get("has_quant_tables") else "unknown"
        if quality < 0 and ghost.get("ghost_trustworthy"):
            # No JPEG tables in the container (PNG export, screenshot, …) but
            # the pixels still carry the history; the ghost curve recovers it.
            quality = ghost["best_quality"]
            quality_source = "ghost"

        # Signals that make the localisers unreliable.
        degraded = 0.0
        if 0 < quality <= 60:
            degraded = max(degraded, clamp((60.0 - quality) / 40.0))
        # NOTE: geometry cues are reported but do NOT move weights until F-1
        # clears AUC ≥ 0.75 and use_resample_cue flips on in thresholds.yaml.
        if ghost["block_count"] < 64:
            degraded = max(degraded, 0.5)

        local_inc = float(local_stats.get("local_inconsistency") or inconsistency)
        fake = clamp(0.5 * local_inc + 0.3 * inconsistency + 0.2 * double)
        # Evidence strength: how much the profile can be trusted to describe the
        # file (real tables > recovered ghost > nothing usable).
        reliability = 0.3
        if quality_source == "container":
            reliability = 0.8
        elif quality_source == "ghost":
            reliability = 0.65
        elif ghost["block_count"] >= 256:
            reliability = 0.45
        reliability = clamp(reliability * (1.0 - 0.4 * clamp(degraded)))

        warnings: List[str] = []
        if quality > 0 and quality <= 60:
            source = "容器量化表" if quality_source == "container" else "像素 JPEG 痕迹"
            warnings.append(
                f"估计 JPEG 质量仅 {quality:.0f}（来源：{source}），定位类模型的结论需下调"
            )
        if ghost.get("double_compression_score", 0) > 0.5:
            # Diagnostic only: this cue is unvalidated and currently over-fires
            # on single-encoded camera JPEGs, so it is reported, not asserted.
            warnings.append(
                f"二次压缩线索（诊断，未验证）：主峰 {ghost['best_quality']:.0f} / 次峰 {ghost['second_quality']:.0f}"
            )
        if local_stats.get("anomaly_area", 0) >= 0.08:
            warnings.append(
                f"局部重压缩不一致区域约占 {100 * float(local_stats['anomaly_area']):.0f}%"
            )

        # Encode generation stamp for sensitivity (primary axis after B3 cliff).
        # Generation count drives the sensitivity policy, so it may only be reported
        # from a *validated* detector. The ghost double-compression cue is
        # explicitly unvalidated (it fails to separate 80→50 and fires at 1.0 on
        # single-encoded camera JPEGs), therefore it stays a diagnostic and never
        # promotes the generation count. Everything here reports at most 1.
        encode_generations = 1 if (quality > 0 or ghost.get("ghost_trustworthy")) else 0

        # Strip the heavy block_best_q matrix from the serialised profile; the
        # anomaly map lives on disk and the summary stats stay in metrics.
        ghost_light = {k: v for k, v in ghost.items() if k != "block_best_q"}
        provenance = self._build_provenance_chain(
            container=container,
            ghost=ghost_light,
            resample=resample,
            cfa=cfa,
            quality=quality,
            quality_source=quality_source,
            encode_generations=encode_generations,
            payload=payload,
        )

        return {
            "fake_score": fake,
            "localization_score": clamp(local_inc),
            "reliability_score": reliability,
            "confidence": clamp(reliability * (1.0 - 0.5 * degraded)),
            "warnings": warnings,
            "mask_uri": anomaly_uris.get("mask_uri"),
            "heatmap_uri": anomaly_uris.get("heatmap_uri"),
            "artifacts": list(anomaly_uris.values()),
            "metrics": {
                "role": "conditioning",
                **container,
                **ghost_light,
                **resample,
                **cfa,
                **local_stats,
                "inconsistency": round(inconsistency, 4),
                "block_quality_spread": round(q_spread, 4),
                "quality_estimate": round(quality, 1) if quality > 0 else -1.0,
                "quality_source": quality_source,
                "encode_generations": encode_generations,
                "degraded": round(clamp(degraded), 4),
                "provenance_concluded": True,
                "provenance_summary": provenance["summary"],
                "provenance_chain": provenance["steps"],
                "encoder_signature": provenance["encoder_signature"],
            },
        }

    # ------------------------------------------------------------------ #
    def _container_profile(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Read the *real* quantization tables from the uploaded file."""
        raw_path = payload.get("source_path") or payload.get("path")
        info: Dict[str, Any] = {
            "has_quant_tables": False,
            "quality_estimate": -1.0,
            "quant_table_luma": [],
            "container_format": "",
            "exif_make": "",
            "exif_software": "",
            "aigc_metadata_hint": "",
            "c2pa_present": False,
        }
        if not raw_path:
            return info
        path = Path(str(raw_path))
        if not path.exists():
            return info
        try:
            from PIL import Image

            with Image.open(path) as handle:
                info["container_format"] = (handle.format or "").upper()
                tables = getattr(handle, "quantization", None) or {}
                meta_dict = getattr(handle, "info", {}) or {}
                # Check PNG / EXIF / XMP / C2PA / AIGC generation tags
                for k in ("parameters", "prompt", "workflow", "Comment", "Software"):
                    val = meta_dict.get(k)
                    if isinstance(val, str) and val.strip():
                        low_v = val.lower()
                        if any(t in low_v for t in ("steps:", "sampler:", "cfg scale", "comfyui", "midjourney", "dall-e", "stable diffusion", "flux")):
                            info["aigc_metadata_hint"] = f"{k}:{val[:96]}"
                        elif k.lower() == "software" and not info["exif_software"]:
                            info["exif_software"] = val[:64]
                try:
                    exif = handle.getexif()
                    if exif:
                        make = str(exif.get(271) or "").strip()
                        model_s = str(exif.get(272) or "").strip()
                        soft = str(exif.get(305) or "").strip()
                        if make or model_s:
                            info["exif_make"] = f"{make} {model_s}".strip()[:64]
                        if soft:
                            info["exif_software"] = soft[:64]
                except Exception:
                    pass
            # Quick magic-scan in first 64 KB for C2PA JUMBF ('c2pa' / 'jumb')
            with path.open("rb") as bf:
                head64 = bf.read(65536)
                if b"c2pa" in head64 or b"urn:uuid:c2pa" in head64:
                    info["c2pa_present"] = True
        except Exception as exc:  # pragma: no cover - exotic containers
            logger.debug("compression: cannot read quant tables (%s)", exc)
            return info
        if not tables:
            return info
        luma_key = 0 if 0 in tables else sorted(tables)[0]
        table = np.asarray(tables[luma_key], dtype=np.float64)
        if table.size != 64:
            return info
        table = table.reshape(8, 8)
        info["has_quant_tables"] = True
        info["quality_estimate"] = quality_from_table(table)
        # Measure departure from standard IJG table to detect custom ISP / social / Adobe tables
        ijg_err = float(np.abs(ijg_table(int(round(info["quality_estimate"]))) - table).mean())
        info["ijg_table_mae"] = round(ijg_err, 3)
        info["quant_table_luma"] = table.astype(int).flatten().tolist()
        return info

    @staticmethod
    def _build_provenance_chain(
        *,
        container: Dict[str, Any],
        ghost: Dict[str, Any],
        resample: Dict[str, Any],
        cfa: Dict[str, Any],
        quality: float,
        quality_source: str,
        encode_generations: int,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Synthesize a deterministic 4-stage encoding & provenance chain for 100% of inputs."""
        fmt = str(container.get("container_format") or "UNKNOWN").upper()
        media = payload.get("media")
        mismatch = bool(getattr(media, "suffix_mismatch", False)) if media is not None else False

        steps: List[str] = []
        # Step 1: Container & byte signature
        if mismatch:
            steps.append(f"容器校验：文件头实测为 {fmt}（与扩展名不一致，存在改后缀或转封装痕迹）")
        else:
            steps.append(f"容器校验：文件头实测为 {fmt} 容器（扩展名一致）")

        # Step 2: Metadata / C2PA / Camera / AIGC tag trace
        if container.get("c2pa_present"):
            steps.append("元数据溯源：检出 C2PA 数字内容凭证签名块（JUMBF）")
        elif container.get("aigc_metadata_hint"):
            steps.append("元数据溯源：容器块检出生成式工作流参数写入痕迹")
        elif container.get("exif_make"):
            steps.append(f"元数据溯源：保留拍摄设备 EXIF 标识（{container['exif_make']}）")
        elif container.get("exif_software"):
            steps.append(f"元数据溯源：保留编辑/导出软件标识（{container['exif_software']}）")
        else:
            steps.append("元数据溯源：EXIF/C2PA 字段已剥离或未写入（常见于社交平台转发或导出清洗）")

        # Step 3: Quantization & encoding path
        ijg_mae = float(container.get("ijg_table_mae") or 0.0)
        if container.get("has_quant_tables"):
            if ijg_mae <= 0.6:
                enc_sig = f"JPEG 标准 IJG 量化表 (Q≈{quality:.0f})"
            else:
                enc_sig = f"JPEG 非标/定制量化表 (等效 Q≈{quality:.0f}, 偏离度 {ijg_mae:.1f})"
            steps.append(f"编码量化链：提取容器亮度量化表，匹配为 {enc_sig}")
        elif quality_source == "ghost" and quality > 0:
            enc_sig = f"{fmt} 无损重封装（像素检出历史 JPEG Q≈{quality:.0f} 痕迹）"
            steps.append(f"编码量化链：当前容器无量化表，但像素 JPEG Ghost 恢复出前序编码 Q≈{quality:.0f}")
        elif fmt in ("PNG", "TIFF", "TIF", "BMP"):
            enc_sig = f"{fmt} 原生无损路径（未检出前序有损 JPEG 网格）"
            steps.append(f"编码量化链：{enc_sig}，推定为单次无损保存")
        elif fmt in ("WEBP", "GIF"):
            enc_sig = f"{fmt} 有损/调色板编码路径"
            steps.append(f"编码量化链：{enc_sig}，采用非 JPEG 变换/调色板压缩")
        else:
            enc_sig = f"{fmt} 通用编码路径"
            steps.append(f"编码量化链：{enc_sig}（编码世代标记 {encode_generations}）")

        # Step 4: Resampling & CFA physical sensor trace
        rs = float(resample.get("resample_score") or 0.0)
        cfa_s = float(cfa.get("cfa_score") or 0.0)
        phys_bits = []
        if rs >= 0.58:
            phys_bits.append(f"检出插值重采样周期痕迹（强度 {rs:.2f}）")
        else:
            phys_bits.append("未见显著全局重采样周期")
        if cfa_s >= 0.35:
            phys_bits.append(f"保留 Bayer CFA 去马赛克残差（{cfa_s:.2f}）")
        else:
            phys_bits.append(f"CFA 传感器残差较弱（{cfa_s:.2f}）")
        steps.append("物理与几何链路：" + "，".join(phys_bits))

        summary = f"{enc_sig}；{'含重采样痕迹' if rs >= 0.58 else '尺度未见重采样'}；编码世代={encode_generations}"
        return {
            "encoder_signature": enc_sig,
            "summary": summary,
            "steps": steps,
        }

    def _ghost_profile(self, rgb: np.ndarray) -> Dict[str, Any]:
        """JPEG ghost: re-encode at a quality sweep and look for error dips.

        The block-level error of a re-encode is *not* monotone in quality: an
        image that was originally saved at quality q barely changes when it is
        re-encoded at q (same quantisation grid) and changes noticeably at any
        other quality. Two separated dips therefore mean two compression
        generations — the classic double-compression cue.
        """
        import cv2

        empty = {
            "ghost_curve": [],
            "ghost_sweep": list(QUALITY_SWEEP),
            "best_quality": -1.0,
            "second_quality": -1.0,
            "double_compression_score": 0.0,
            "block_best_q": [],
            "block_count": 0,
            "ghost_q_spread": 0.0,
        }

        image = np.ascontiguousarray(rgb.astype(np.uint8))
        h, w = image.shape[:2]
        h8, w8 = h // 8, w // 8
        if h8 < 2 or w8 < 2:
            return empty
        bgr = cv2.cvtColor(image[: h8 * 8, : w8 * 8], cv2.COLOR_RGB2BGR)
        base = bgr.astype(np.float32)

        block_errors: List[np.ndarray] = []
        used_qualities: List[int] = []
        for quality in QUALITY_SWEEP:
            ok, buffer = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            )
            if not ok:
                continue
            decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded is None:
                continue
            diff = np.abs(decoded.astype(np.float32) - base).mean(axis=2)
            block_errors.append(diff.reshape(h8, 8, w8, 8).mean(axis=(1, 3)))
            used_qualities.append(int(quality))

        if len(block_errors) < 3:
            return empty

        errors = np.stack(block_errors)  # (n_quality, rows, cols)
        mean_curve = errors.mean(axis=(1, 2))
        sweep = np.asarray(used_qualities, dtype=np.float64)

        best_index = int(np.argmin(mean_curve))
        best_quality = float(sweep[best_index])

        # A second, separated local minimum = a second compression generation.
        second_quality, double_score = -1.0, 0.0
        candidates = [
            i for i in range(len(sweep)) if abs(sweep[i] - best_quality) >= 10
        ]
        if candidates:
            second_index = min(candidates, key=lambda i: mean_curve[i])
            e2 = float(mean_curve[second_index])
            left = float(mean_curve[second_index - 1]) if second_index > 0 else e2
            right = (
                float(mean_curve[second_index + 1])
                if second_index + 1 < len(mean_curve)
                else e2
            )
            if e2 <= left and e2 <= right:
                second_quality = float(sweep[second_index])
                # How deep the second dip is, relative to the global minimum.
                e1 = float(mean_curve[best_index]) + 1e-6
                depth = (min(left, right) - e2) / (e1 + 1e-6)
                double_score = clamp(depth * 4.0)

        block_best = np.argmin(errors, axis=0).astype(np.float32)
        block_count = int(block_best.size)
        spread = float(np.std(block_best) / max(1.0, len(sweep))) if block_count else 0.0

        # How much of a dip the winner is: a clean JPEG history produces a deep minimum
        # inside the sweep, while a never-compressed image just slopes towards the
        # highest quality (minimum on the upper boundary).
        at_upper_boundary = best_index == len(mean_curve) - 1
        curve_median = float(np.median(mean_curve)) + 1e-6
        dip = float((curve_median - float(mean_curve[best_index])) / curve_median)
        # A minimum on the *lower* boundary is a real answer ("very low quality"),
        # not a degenerate one — only the upper boundary means "no JPEG history".
        ghost_trustworthy = (not at_upper_boundary) and dip >= 0.5

        return {
            "ghost_curve": [round(float(v), 4) for v in mean_curve],
            "ghost_sweep": used_qualities,
            "best_quality": best_quality,
            "second_quality": second_quality,
            "double_compression_score": round(double_score, 4),
            "ghost_dip": round(clamp(dip), 4),
            "ghost_trustworthy": ghost_trustworthy,
            "block_best_q": block_best.tolist(),
            "block_count": block_count,
            "ghost_q_spread": round(spread, 4),
        }

    def _resampling_profile(self, gray: np.ndarray) -> Dict[str, Any]:
        """Geometry-axis cues (Sobel periodogram + dual-grid mismatch).

        The legacy single-grid contrast failed validation on real CASIA JPEGs
        (contrast 0.02–0.18, cyclic phase). New candidates live in
        ``geometry_cues`` and remain report-only until F-1 clears AUC ≥ 0.75.
        """
        from services.image_forensics.geometry_cues import combined_geometry_score

        geo = combined_geometry_score(gray)
        # Keep the old grid keys for backwards-compatible dashboards.
        grid, offset = self._grid_profile(gray)
        geo["grid_contrast"] = round(grid or 0.0, 4)
        geo["grid_offset"] = offset
        return geo

    def _emit_local_ghost(
        self,
        ghost: Dict[str, Any],
        image_hw: Tuple[int, int],
        payload: Dict[str, Any],
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Build the block-level ghost anomaly map and optional TruFor IoU."""
        import cv2

        from services.core.utils import artifact_uri, imwrite
        from services.image_forensics.geometry_cues import (
            ghost_anomaly_map,
            mask_anomaly_iou,
        )

        block = np.asarray(ghost.get("block_best_q") or [], dtype=np.float32)
        sweep_len = max(1, len(ghost.get("ghost_sweep") or QUALITY_SWEEP))
        if block.ndim == 1 and block.size:
            # Flattened list from a previous serialisation — reshape unknown.
            side = int(np.sqrt(block.size))
            if side * side == block.size:
                block = block.reshape(side, side)
            else:
                block = block.reshape(1, -1)
        anomaly, stats = ghost_anomaly_map(block, sweep_len)
        uris: Dict[str, str] = {}

        # Optional consistency with a localisation mask (TruFor etc.).
        mask = payload.get("localization_mask")
        if mask is None and payload.get("localization_mask_path"):
            mask = cv2.imread(str(payload["localization_mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                mask = mask.astype(np.float32) / 255.0
        if mask is not None:
            stats["ghost_mask_iou"] = mask_anomaly_iou(anomaly, mask)
        else:
            stats["ghost_mask_iou"] = -1.0

        out_dir = payload.get("artifact_dir")
        if out_dir is not None and anomaly.size >= 4:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = str(payload.get("stem") or "compression")
            h, w = int(image_hw[0]), int(image_hw[1])
            up = cv2.resize(anomaly, (w, h), interpolation=cv2.INTER_NEAREST)
            heat = (np.clip(up, 0, 1) * 255).astype(np.uint8)
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
            heat_path = out_dir / f"{stem}_ghost_anomaly.png"
            mask_path = out_dir / f"{stem}_ghost_anomaly_mask.png"
            if imwrite(heat_path, heat_color):
                uris["heatmap_uri"] = artifact_uri(heat_path)
            bin_mask = ((up >= 0.25) * 255).astype(np.uint8)
            if imwrite(mask_path, bin_mask):
                uris["mask_uri"] = artifact_uri(mask_path)
            # Keep a compact numpy dump for offline IoU scripts.
            np.save(out_dir / f"{stem}_ghost_anomaly.npy", up.astype(np.float16))
        return stats, uris

    @staticmethod
    def _grid_profile(gray: np.ndarray) -> Tuple[Optional[float], Optional[List[int]]]:
        """Return (contrast, [dy, dx]) of the 8×8 blockiness grid.

        Blockiness is the *boundary* gradient divided by the *interior* gradient
        for each of the 8 phases. Comparing phase means against each other (as
        the first version did) drowns the 1-pixel boundary signal in the 7
        interior pixels.
        """
        h, w = gray.shape
        if h < 64 or w < 64:
            return None, None

        col_diff = np.abs(np.diff(gray, axis=1))  # vertical edges, one per column gap
        row_diff = np.abs(np.diff(gray, axis=0))  # horizontal edges, one per row gap
        cols = np.arange(col_diff.shape[1]) % 8
        rows = np.arange(row_diff.shape[0]) % 8

        col_phase = np.array(
            [col_diff[:, cols == phase].mean() if np.any(cols == phase) else 0.0
             for phase in range(8)]
        )
        row_phase = np.array(
            [row_diff[rows == phase, :].mean() if np.any(rows == phase) else 0.0
             for phase in range(8)]
        )

        candidates = []
        for phase_values, axis in ((col_phase, "x"), (row_phase, "y")):
            if phase_values.size == 0 or phase_values.max() <= 1e-6:
                continue
            peak = float(phase_values.max())
            floor = float(np.median(phase_values)) + 1e-6
            candidates.append(((peak - floor) / peak, axis, int(np.argmax(phase_values))))

        if not candidates:
            return 0.0, None
        contrast, axis, phase_index = max(candidates, key=lambda item: item[0])
        offset = [phase_index, 0] if axis == "x" else [0, phase_index]
        return clamp(contrast), offset

    def _cfa_profile(self, rgb: np.ndarray) -> Dict[str, float]:
        """Demosaicing residue: real camera captures show a 2×2 chroma pattern."""
        import cv2

        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            return {"cfa_score": 0.0}
        rb = (rgb[..., 0] + rgb[..., 2]) / 2.0
        high = rb - cv2.GaussianBlur(rb, (0, 0), 1.0)
        phases = [
            float(high[0::2, 0::2].mean()),
            float(high[0::2, 1::2].mean()),
            float(high[1::2, 0::2].mean()),
            float(high[1::2, 1::2].mean()),
        ]
        spread = float(np.std(phases))
        scale = float(np.mean(np.abs(phases))) + 1e-6
        return {"cfa_score": round(clamp(spread / scale * 1.5), 4)}

    @staticmethod
    def _inconsistency(block_best_q: Any) -> Tuple[float, float]:
        """How much of the image disagrees with the dominant compression quality.

        A single-compressed image has every block voting for the same quality;
        a spliced region usually carries a different history, which shows up as
        a cluster of blocks off the modal quality.
        """
        arr = np.asarray(block_best_q, dtype=np.float32).reshape(-1)
        if arr.size < 16:
            return 0.0, 0.0
        values, counts = np.unique(arr, return_counts=True)
        modal = float(values[int(np.argmax(counts))])
        close = float(np.mean(np.abs(arr - modal) <= 1.0))
        spread = float(np.std(arr) / max(1e-6, float(np.ptp(arr)) or 1.0))
        return clamp((1.0 - close) * 1.6), spread