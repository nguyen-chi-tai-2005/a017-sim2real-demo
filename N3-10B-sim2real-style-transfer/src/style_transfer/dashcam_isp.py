"""Zero-GPU Sim2Real enhancers: Soft-Window FDA (Lab/RGB) and lightweight Dashcam ISP.

Designed to improve visual realism and domain alignment with real dashcam footage
(e.g. BDD100K) without generative hallucination, GPU compute, or bounding-box drift.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import fft


def _validate_rgb_uint8(image: np.ndarray, name: str = "image") -> None:
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError(f"{name} must be a non-empty HxWx3 RGB uint8 array")


def _soft_low_freq_mask(height: int, width: int, beta: float, window: str = "gaussian") -> np.ndarray:
    """Build a smooth [0, 1] low-frequency mask centered at DC to prevent Gibbs ringing."""
    if not math.isfinite(beta) or not 0.0 <= beta <= 0.5:
        raise ValueError("beta must be finite and in [0, 0.5]")
    if beta == 0.0:
        return np.zeros((height, width), dtype=np.float32)

    radius = max(1.0, min(height, width) * beta)
    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    dist = np.sqrt((yy - cy).astype(np.float32) ** 2 + (xx - cx).astype(np.float32) ** 2)

    if window == "gaussian":
        # Full weight at DC, smooth Gaussian roll-off with sigma = radius.
        mask = np.exp(-0.5 * (dist / radius) ** 2).astype(np.float32)
    elif window == "cosine":
        # Raised-cosine (Hann-like) taper reaching 0 at 2 * radius.
        ratio = np.clip(dist / (2.0 * radius), 0.0, 1.0)
        mask = (0.5 * (1.0 + np.cos(np.pi * ratio))).astype(np.float32)
    else:
        raise ValueError(f"Unsupported window type: {window!r} (use 'gaussian' or 'cosine')")
    return mask


def _soft_fda_channel(src_ch: np.ndarray, trg_ch: np.ndarray, mask: np.ndarray, weight: float) -> np.ndarray:
    """Blend low-frequency amplitude of one 2D channel while preserving source phase."""
    if weight <= 0.0:
        return src_ch
    src_fft = fft.fftshift(fft.fft2(src_ch.astype(np.float32)))
    trg_amp = fft.fftshift(np.abs(fft.fft2(trg_ch.astype(np.float32))))
    src_amp = np.abs(src_fft)
    blend = np.clip(mask * float(weight), 0.0, 1.0)
    new_amp = (1.0 - blend) * src_amp + blend * trg_amp
    reconstructed = fft.ifft2(fft.ifftshift(new_amp * np.exp(1j * np.angle(src_fft)))).real
    return reconstructed


def soft_fda_np(
    src_img: np.ndarray,
    trg_img: np.ndarray,
    beta: float = 0.015,
    *,
    window: str = "gaussian",
    lab_mode: bool = True,
    luma_weight: float = 0.65,
    chroma_weight: float = 1.0,
) -> np.ndarray:
    """Apply ringing-free Soft-Window FDA, optionally separating CIE Lab luma and chroma.

    Using a lower ``luma_weight`` than ``chroma_weight`` shifts global color cast strongly
    toward the target dashcam domain while preserving local object edge contrast.
    """
    _validate_rgb_uint8(src_img, "src_img")
    _validate_rgb_uint8(trg_img, "trg_img")
    if beta == 0.0:
        return src_img.copy()
    if not (0.0 <= luma_weight <= 1.0 and 0.0 <= chroma_weight <= 1.0):
        raise ValueError("luma_weight and chroma_weight must be in [0, 1]")

    height, width = src_img.shape[:2]
    if trg_img.shape[:2] != (height, width):
        trg_resized = cv2.resize(trg_img, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        trg_resized = trg_img

    mask = _soft_low_freq_mask(height, width, beta, window=window)

    if lab_mode:
        src_lab = cv2.cvtColor(src_img, cv2.COLOR_RGB2LAB).astype(np.float32)
        trg_lab = cv2.cvtColor(trg_resized, cv2.COLOR_RGB2LAB).astype(np.float32)
        out_lab = np.empty_like(src_lab)
        weights = (luma_weight, chroma_weight, chroma_weight)
        for ch, w in enumerate(weights):
            out_lab[..., ch] = _soft_fda_channel(src_lab[..., ch], trg_lab[..., ch], mask, w)
        out_lab = np.rint(np.clip(out_lab, 0.0, 255.0)).astype(np.uint8)
        return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)

    out_rgb = np.empty((height, width, 3), dtype=np.float32)
    for ch in range(3):
        out_rgb[..., ch] = _soft_fda_channel(src_img[..., ch], trg_resized[..., ch], mask, chroma_weight)
    return np.rint(np.clip(out_rgb, 0.0, 255.0)).astype(np.uint8)


def apply_dashcam_isp(
    image: np.ndarray,
    *,
    s_curve_strength: float = 0.14,
    blur_sigma: float = 0.30,
    noise_std: float = 1.8,
    vignette_strength: float = 0.06,
    jpeg_quality: int = 88,
    seed: int = 42,
) -> np.ndarray:
    """Apply conservative, geometry-preserving dashcam camera ISP characteristics.

    All operations are strictly pixel-aligned (zero spatial warp/shift) so 2D bounding
    boxes remain exact. Any stage can be disabled by passing 0 (or jpeg_quality=0).
    """
    _validate_rgb_uint8(image, "image")
    if not 0.0 <= s_curve_strength <= 1.0:
        raise ValueError("s_curve_strength must be in [0, 1]")
    if blur_sigma < 0.0 or noise_std < 0.0:
        raise ValueError("blur_sigma and noise_std must be non-negative")
    if not 0.0 <= vignette_strength <= 0.5:
        raise ValueError("vignette_strength must be in [0, 0.5]")
    if jpeg_quality != 0 and not (30 <= jpeg_quality <= 100):
        raise ValueError("jpeg_quality must be 0 (disabled) or in [30, 100]")

    work = image.astype(np.float32) / 255.0

    # 1. Mild optical anti-aliasing to soften razor-sharp CGI polygon edges.
    if blur_sigma > 0.0:
        work = cv2.GaussianBlur(work, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # 2. Subtle dashcam S-curve tone mapping (highlight roll-off + shadow lift).
    if s_curve_strength > 0.0:
        s_curve = work * work * (3.0 - 2.0 * work)  # smoothstep S-curve on [0, 1]
        # Slight black-level lift typical of CMOS dashcam sensors.
        s_curve = 0.015 + 0.975 * s_curve
        work = (1.0 - s_curve_strength) * work + s_curve_strength * s_curve

    # 3. Gentle wide-angle lens vignette.
    if vignette_strength > 0.0:
        h, w = work.shape[:2]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = np.clip((xx * xx + yy * yy) * 0.5, 0.0, 1.0)
        falloff = 1.0 - vignette_strength * (r2 * r2)
        work = work * falloff[..., None]

    # 4. Signal-dependent CMOS sensor noise (read + mild shot noise).
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        sigma = (noise_std / 255.0) * (0.6 + 0.8 * np.sqrt(np.clip(work, 0.0, 1.0)))
        work = work + rng.normal(0.0, 1.0, size=work.shape).astype(np.float32) * sigma

    out = np.rint(np.clip(work * 255.0, 0.0, 255.0)).astype(np.uint8)

    # 5. Mild dashcam JPEG codec quantization.
    if jpeg_quality > 0:
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode JPEG in apply_dashcam_isp")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        out = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    return out
