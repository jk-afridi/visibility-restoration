"""Single-image haze removal with the Dark Channel Prior.

Reference: K. He, J. Sun, X. Tang, "Single Image Haze Removal Using Dark
Channel Prior", CVPR 2009 / IEEE TPAMI 2011.

Haze model (how a foggy photo is formed):
    I(x) = J(x) t(x) + A (1 - t(x))
    I = hazy photo, J = clear scene, A = colour of the haze ("airlight"),
    t = transmission: how much scene light gets through the haze (1 = none lost).

Dark channel prior: in clear outdoor photos, most small patches contain some
pixel that is very dark in at least one colour channel (shadows, colourful
objects). Haze adds A, which lifts those dark pixels, so the darkness of a
patch tells us how much haze is in front of it.
"""
from __future__ import annotations

import cv2
import numpy as np


def dark_channel(img: np.ndarray, patch: int = 15) -> np.ndarray:
    """min over colour channels, then a min filter over a patch x patch window
    (the order-statistics 'min filter' of Lecture 11)."""
    m = img.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(m, kernel)


def atmospheric_light(img: np.ndarray, dark: np.ndarray, top: float = 0.001) -> np.ndarray:
    """A = mean colour of the input at the 0.1 % haziest pixels (brightest dark channel)."""
    n = max(1, int(dark.size * top))
    idx = np.argsort(dark.ravel())[-n:]
    return img.reshape(-1, 3)[idx].mean(axis=0)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of ``src`` that follows the edges of ``guide``
    (He et al., 2010). Built only from box (mean) filters."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_i, mean_p = box(guide), box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def dehaze(bgr: np.ndarray, omega: float = 0.95, t0: float = 0.1, patch: int = 15) -> dict:
    """Remove haze from an 8-bit BGR image. Returns the result and every
    intermediate map (for display and explanation)."""
    img = bgr.astype(np.float32) / 255.0
    dark = dark_channel(img, patch)
    A = atmospheric_light(img, dark)
    # transmission estimate: dark channel of the haze-normalised image
    t_raw = 1.0 - omega * dark_channel(img / np.maximum(A, 1e-3), patch)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = max(8, int(0.04 * max(img.shape[:2])))      # ~60 px for a 1500 px photo
    t = np.clip(guided_filter(gray, t_raw, r, 1e-3), 0, 1)
    # invert the haze model: J = (I - A) / max(t, t0) + A
    J = (img - A) / np.maximum(t, t0)[..., None] + A
    out = np.clip(J * 255, 0, 255).astype(np.uint8)
    return {"result": out, "dark_channel": dark, "transmission_raw": t_raw,
            "transmission": t, "airlight": A[::-1] * 255}   # airlight reported as RGB
