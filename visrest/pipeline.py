"""One entry point used by both the command line and the desktop app."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .dehaze import dehaze
from .lowlight import enhance, enhance_dual


@dataclass
class Params:
    mode: str = "auto"          # "auto" | "lowlight" | "dehaze"
    gamma: float = 0.6          # low light: smaller = brighter
    dual: bool = False          # low light: also fix over-exposed parts
    denoise: bool = True        # low light: remove the noise that brightening reveals
    omega: float = 0.95         # dehaze: fraction of haze removed (1 = all)
    patch: int = 15             # dehaze: dark-channel window size
    t0: float = 0.1             # dehaze: lower limit of transmission


@dataclass
class Output:
    result: np.ndarray
    method: str
    maps: list = field(default_factory=list)     # [(BGR image, label), ...]
    info: str = ""
    seconds: float = 0.0


def map_to_bgr(m: np.ndarray) -> np.ndarray:
    """Show a float map with its range stretched to 0-255 (Lecture 6 scaling)."""
    lo, hi = float(np.percentile(m, 1)), float(np.percentile(m, 99))
    u = np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)


def looks_hazy(bgr: np.ndarray) -> bool:
    """Bright, low-contrast images whose darkest channel is still bright are
    hazy; otherwise the photo is treated as low-light."""
    img = bgr.astype(np.float32) / 255
    return float(img.mean()) > 0.35 and float(img.min(axis=2).mean()) > 0.25


def limit_size(bgr: np.ndarray, max_side: int) -> np.ndarray:
    big = max(bgr.shape[:2])
    if big <= max_side:
        return bgr
    s = max_side / big
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def process(bgr: np.ndarray, p: Params, live: bool = False) -> Output:
    """Restore one image. ``live=True`` trades a little quality for speed
    (smaller illumination solve, no slow denoising) for webcam video."""
    t = time.perf_counter()
    method = p.mode if p.mode != "auto" else ("dehaze" if looks_hazy(bgr) else "lowlight")
    if method == "dehaze":
        r = dehaze(bgr, omega=p.omega, t0=p.t0, patch=p.patch)
        maps = [(map_to_bgr(r["dark_channel"]), "dark channel"),
                (map_to_bgr(r["transmission"]), "transmission t(x)")]
        info = "airlight A (RGB) = " + ", ".join(str(int(round(v))) for v in r["airlight"])
    else:
        if p.dual and not live:
            r = enhance_dual(bgr, p.gamma, denoise=p.denoise)
            maps = []
        else:
            r = enhance(bgr, p.gamma, denoise=p.denoise and not live,
                        solve_size=160 if live else 480)
            maps = [(map_to_bgr(r["illumination_initial"]), "initial illumination"),
                    (map_to_bgr(r["illumination"]), "refined illumination T")]
        info = f"gamma = {p.gamma:.2f}" + (", DUAL" if p.dual and not live else "")
    return Output(r["result"], method, maps, info, time.perf_counter() - t)
