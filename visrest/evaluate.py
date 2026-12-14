"""Step 3: compare our methods with simple baselines, with numbers.

Two ways to get test pairs (degraded image + the true clear image):
* ``--clear DIR``: your own clear daylight photos. Each one is darkened and
  hazed synthetically with known settings, which is how standard datasets
  such as RESIDE (haze) are built.
* ``--pairs LOW_DIR HIGH_DIR``: real pairs with matching file names, e.g. the
  LOL low-light dataset (low/ and high/ folders).

Scores (higher is better):
* PSNR (dB): pixel-wise closeness to the true image.
* SSIM (0-1): structural similarity (Wang et al., 2004), closer to how
  people judge quality.
"""
from __future__ import annotations

import csv
import glob
import os
import time

import cv2
import numpy as np

from .pipeline import Params, limit_size, process

EXT = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


# ---------------------------------------------------------------- metrics
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM on luminance with an 11x11 Gaussian window (sigma 1.5)."""
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx**2, g(y * y) - my**2, g(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return float(m.mean())


# --------------------------------------------------------------- baselines
def hist_eq(bgr):
    """Histogram equalisation of the brightness channel (Lecture 8)."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def clahe(bgr):
    """Contrast-limited adaptive histogram equalisation on L of Lab."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma_correct(bgr, g=0.4):
    lut = (255 * (np.arange(256) / 255) ** g).astype(np.uint8)
    return cv2.LUT(bgr, lut)


METHODS = {
    "lowlight": {
        "Histogram eq.": hist_eq,
        "CLAHE": clahe,
        "Gamma 0.4": gamma_correct,
        "LIME (ours)": lambda im: process(im, Params(mode="lowlight")).result,
        "DUAL (ours)": lambda im: process(im, Params(mode="lowlight", dual=True)).result,
    },
    "dehaze": {
        "Histogram eq.": hist_eq,
        "CLAHE": clahe,
        "Dark channel (ours)": lambda im: process(im, Params(mode="dehaze")).result,
    },
}


# ------------------------------------------------------- synthetic degradation
def make_dark(clear, rng):
    """Low light: less light (scale), camera tone curve (power), sensor noise."""
    j = clear.astype(np.float32) / 255
    level = rng.uniform(0.08, 0.25)
    low = (j ** rng.uniform(1.3, 1.8)) * level + rng.normal(0, rng.uniform(0.005, 0.015), j.shape)
    return np.clip(low * 255, 0, 255).astype(np.uint8)


def make_hazy(clear, rng):
    """Haze model I = J t + A (1 - t), haze thicker towards the top (farther)."""
    j = clear.astype(np.float32) / 255
    h, w = j.shape[:2]
    depth = np.linspace(rng.uniform(0.8, 1.2), rng.uniform(0.1, 0.4), h)[:, None] * np.ones((1, w))
    depth = cv2.GaussianBlur(depth + 0.15 * rng.random((h, w)), (0, 0), 25)
    t = np.exp(-rng.uniform(1.0, 2.0) * depth)[..., None]
    a = rng.uniform(0.75, 0.95)
    hazy = j * t + a * (1 - t)
    return np.clip(hazy * 255, 0, 255).astype(np.uint8)


def list_images(folder):
    return sorted(p for e in EXT for p in glob.glob(os.path.join(folder, e)))


def build_cases(clear_dir=None, pairs=None, max_side=800, seed=0):
    """Return a list of (task, name, degraded, truth)."""
    rng = np.random.default_rng(seed)
    cases = []
    if clear_dir:
        for p in list_images(clear_dir):
            im = cv2.imread(p)
            if im is None:
                continue
            im = limit_size(im, max_side)
            name = os.path.splitext(os.path.basename(p))[0]
            cases.append(("lowlight", name, make_dark(im, rng), im))
            cases.append(("dehaze", name, make_hazy(im, rng), im))
    if pairs:
        low_dir, high_dir = pairs
        for p in list_images(low_dir):
            q = os.path.join(high_dir, os.path.basename(p))
            a, b = cv2.imread(p), cv2.imread(q)
            if a is None or b is None:
                continue
            a, b = limit_size(a, max_side), limit_size(b, max_side)
            cases.append(("lowlight", os.path.splitext(os.path.basename(p))[0], a, b))
    return cases


# ------------------------------------------------------------------ running
def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def evaluate(cases, out_dir, progress=print):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for task, name, degraded, truth in cases:
        tiles = [label(degraded, "input")]
        for mname, fn in METHODS[task].items():
            t = time.perf_counter()
            res = fn(degraded)
            dt = time.perf_counter() - t
            rows.append({"task": task, "image": name, "method": mname, "psnr": psnr(res, truth),
                         "ssim": ssim(res, truth), "seconds": dt})
            tiles.append(label(res, f"{mname}  {rows[-1]['psnr']:.1f} dB / {rows[-1]['ssim']:.2f}"))
        tiles.append(label(truth, "true clear image"))
        w = 360
        tiles = [cv2.resize(t, (w, int(t.shape[0] * w / t.shape[1]))) for t in tiles]
        cv2.imwrite(os.path.join(out_dir, f"grid_{task}_{name}.jpg"), np.hstack(tiles))
        progress(f"{task:8} {name}: done")
    with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = summarise(rows)
    write_markdown(summary, len(cases), out_dir)
    plot(summary, out_dir)
    return summary


def summarise(rows):
    out = {}
    for r in rows:
        k = (r["task"], r["method"])
        out.setdefault(k, []).append(r)
    return {k: {"psnr": np.mean([r["psnr"] for r in v]), "ssim": np.mean([r["ssim"] for r in v]),
                "seconds": np.mean([r["seconds"] for r in v]), "n": len(v)} for k, v in out.items()}


def write_markdown(summary, n_cases, out_dir):
    lines = ["# Evaluation results", "",
             "Mean scores over all test images. Higher PSNR and SSIM are better.", ""]
    for task, title in (("lowlight", "Low-light enhancement"), ("dehaze", "Haze removal")):
        items = [(m, s) for (t, m), s in summary.items() if t == task]
        if not items:
            continue
        lines += [f"## {title} ({items[0][1]['n']} images)", "",
                  "| Method | PSNR (dB) | SSIM | Time per image (s) |", "| --- | --- | --- | --- |"]
        best_p = max(s["psnr"] for _, s in items)
        best_s = max(s["ssim"] for _, s in items)
        for m, s in items:
            p = f"**{s['psnr']:.2f}**" if s["psnr"] == best_p else f"{s['psnr']:.2f}"
            q = f"**{s['ssim']:.3f}**" if s["ssim"] == best_s else f"{s['ssim']:.3f}"
            lines.append(f"| {m} | {p} | {q} | {s['seconds']:.2f} |")
        lines.append("")
    with open(os.path.join(out_dir, "results.md"), "w") as fh:
        fh.write("\n".join(lines))


def plot(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = [t for t in ("lowlight", "dehaze") if any(k[0] == t for k in summary)]
    fig, axes = plt.subplots(len(tasks), 2, figsize=(11, 3.4 * len(tasks)), squeeze=False)
    for row, task in zip(axes, tasks):
        items = [(m, s) for (t, m), s in summary.items() if t == task]
        names = [m for m, _ in items]
        colors = ["#ff5a1f" if "ours" in m else "#9aa0aa" for m in names]
        for ax, key, unit in ((row[0], "psnr", "PSNR (dB)"), (row[1], "ssim", "SSIM")):
            vals = [s[key] for _, s in items]
            bars = ax.barh(names, vals, color=colors)
            for b, v in zip(bars, vals):
                ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.2f}", va="center", fontsize=9)
            ax.set_title(f"{'Low light' if task == 'lowlight' else 'Haze'}: {unit}", loc="left", fontsize=11)
            ax.invert_yaxis()
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scores.png"), dpi=130)
    plt.close(fig)
