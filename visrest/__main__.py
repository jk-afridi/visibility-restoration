"""Command line:

  python -m visrest lowlight  photo.jpg            brighten a dark photo
  python -m visrest dehaze    photo.jpg            remove haze / fog
  python -m visrest auto      photo.jpg            decide which one is needed

Each command writes two files next to the input (or into --out):
  photo_<method>.jpg          the restored image
  photo_<method>_steps.jpg    before | intermediate maps | after, labelled
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

from .dehaze import dehaze
from .lowlight import enhance, enhance_dual


def _label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _map_to_bgr(m):
    """Show a map with its full range stretched to 0-255 (Lecture 6 scaling)."""
    lo, hi = float(np.percentile(m, 1)), float(np.percentile(m, 99))
    u = np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)


def steps_image(panels, width=520):
    tiles = []
    for img, text in panels:
        s = width / img.shape[1]
        tiles.append(_label(cv2.resize(img, (width, int(img.shape[0] * s))), text))
    return np.hstack(tiles)


def looks_hazy(bgr) -> bool:
    """Bright, low-contrast images with a bright dark channel are hazy;
    otherwise treat the photo as low-light."""
    img = bgr.astype(np.float32) / 255
    return float(img.mean()) > 0.35 and float(img.min(axis=2).mean()) > 0.25


def run(method, path, out_dir=None, gamma=0.6, dual=False):
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"cannot read image {path!r}")
    big = max(bgr.shape[:2])
    if big > 1600:                                   # keep it fast on a laptop
        s = 1600 / big
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if method == "auto":
        method = "dehaze" if looks_hazy(bgr) else "lowlight"
        print(f"auto: this looks like a {'hazy' if method == 'dehaze' else 'dark'} photo -> {method}")
    t = time.perf_counter()
    if method == "dehaze":
        r = dehaze(bgr)
        panels = [(bgr, "1 hazy input"), (_map_to_bgr(r["dark_channel"]), "2 dark channel"),
                  (_map_to_bgr(r["transmission"]), "3 transmission t(x)"), (r["result"], "4 dehazed")]
        info = f"airlight A (RGB) = {np.round(r['airlight']).astype(int).tolist()}"
    else:
        r = enhance_dual(bgr, gamma) if dual else enhance(bgr, gamma)
        if dual:
            panels = [(bgr, "1 low-light input"), (r["result"], "2 enhanced (DUAL)")]
        else:
            panels = [(bgr, "1 low-light input"), (_map_to_bgr(r["illumination_initial"]), "2 initial illumination"),
                      (_map_to_bgr(r["illumination"]), "3 refined illumination T"), (r["result"], "4 enhanced R = L / T")]
        info = f"gamma = {gamma}"
    dt = time.perf_counter() - t
    base = os.path.splitext(os.path.basename(path))[0]
    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, f"{base}_{method}.jpg")
    steps_path = os.path.join(out_dir, f"{base}_{method}_steps.jpg")
    cv2.imwrite(res_path, r["result"])
    cv2.imwrite(steps_path, steps_image(panels))
    print(f"{method}: {bgr.shape[1]}x{bgr.shape[0]} in {dt:.1f} s, {info}")
    print(f"saved {res_path}\nsaved {steps_path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="visrest", description="Visibility restoration: low light and haze")
    p.add_argument("method", choices=["lowlight", "dehaze", "auto"])
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default=None, help="output folder (default: next to the input)")
    p.add_argument("--gamma", type=float, default=0.6, help="low light: smaller = brighter (0.4-0.9)")
    p.add_argument("--dual", action="store_true", help="low light: also fix over-exposed areas")
    a = p.parse_args(argv)
    for path in a.images:
        run(a.method, path, a.out, a.gamma, a.dual)


if __name__ == "__main__":
    main()
