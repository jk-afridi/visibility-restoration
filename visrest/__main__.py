"""Command line:

  python -m visrest lowlight  photo.jpg            brighten a dark photo
  python -m visrest dehaze    photo.jpg            remove haze / fog
  python -m visrest auto      photo.jpg            decide which one is needed
  python -m visrest app                            open the desktop app
  python -m visrest evaluate --clear photos/       compare with baselines (scores, charts)

Each command writes two files next to the input (or into --out):
  photo_<method>.jpg          the restored image
  photo_<method>_steps.jpg    before | intermediate maps | after, labelled
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

from .pipeline import Params, limit_size, process


def _label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def steps_image(panels, width=520):
    """Put the labelled panels side by side at the same width."""
    tiles = []
    for img, text in panels:
        s = width / img.shape[1]
        tiles.append(_label(cv2.resize(img, (width, int(img.shape[0] * s))), text))
    return np.hstack(tiles)


def run(method, path, out_dir=None, gamma=0.6, dual=False):
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"cannot read image {path!r}")
    bgr = limit_size(bgr, 1600)                      # keep it fast on a laptop
    out = process(bgr, Params(mode=method, gamma=gamma, dual=dual))
    if method == "auto":
        print(f"auto: this looks like a {'hazy' if out.method == 'dehaze' else 'dark'} photo -> {out.method}")
    names = {"dehaze": ("hazy input", "dehazed"), "lowlight": ("low-light input", "enhanced R = L / T")}
    first, last = names[out.method]
    panels = [(bgr, f"1 {first}")] + [(m, f"{i + 2} {lbl}") for i, (m, lbl) in enumerate(out.maps)]
    panels.append((out.result, f"{len(panels) + 1} {last}"))
    base = os.path.splitext(os.path.basename(path))[0]
    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, f"{base}_{out.method}.jpg")
    steps_path = os.path.join(out_dir, f"{base}_{out.method}_steps.jpg")
    cv2.imwrite(res_path, out.result)
    cv2.imwrite(steps_path, steps_image(panels))
    print(f"{out.method}: {bgr.shape[1]}x{bgr.shape[0]} in {out.seconds:.1f} s, {out.info}")
    print(f"saved {res_path}\nsaved {steps_path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="visrest", description="Visibility restoration: low light and haze")
    p.add_argument("method", choices=["lowlight", "dehaze", "auto", "app", "evaluate"])
    p.add_argument("--clear", default=None, help="evaluate: folder of clear photos to degrade")
    p.add_argument("--pairs", nargs=2, default=None, metavar=("LOW_DIR", "HIGH_DIR"),
                   help="evaluate: real low/high pairs with matching names (e.g. LOL)")
    p.add_argument("images", nargs="*")
    p.add_argument("--out", default=None, help="output folder (default: next to the input)")
    p.add_argument("--gamma", type=float, default=0.6, help="low light: smaller = brighter (0.4-0.9)")
    p.add_argument("--dual", action="store_true", help="low light: also fix over-exposed areas")
    a = p.parse_args(argv)
    if a.method == "app":
        from .app import main as app_main
        return app_main(a.images[:1])
    if a.method == "evaluate":
        from .evaluate import build_cases, evaluate
        cases = build_cases(a.clear, a.pairs)
        if not cases:
            p.error("no test images: use --clear FOLDER or --pairs LOW_DIR HIGH_DIR")
        out = a.out or "evaluation"
        evaluate(cases, out)
        print(f"wrote {out}/results.md, scores.csv, scores.png and grid_*.jpg")
        return
    if not a.images:
        p.error("give at least one image")
    for path in a.images:
        run(a.method, path, a.out, a.gamma, a.dual)


if __name__ == "__main__":
    main()
