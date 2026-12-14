"""Low-light image enhancement with LIME (illumination map estimation).

Reference: X. Guo, Y. Li, H. Ling, "LIME: Low-Light Image Enhancement via
Illumination Map Estimation", IEEE Transactions on Image Processing, 2017.

Retinex model (Lecture 4: f = i * r):
    L(x) = R(x) * T(x)
    L = dark photo, R = the scene as it should look (reflectance),
    T = illumination map: how much light fell on each point.
If we can estimate T, the enhanced image is simply R = L / T.

Steps
1. Initial illumination: T0(x) = max over R, G, B of L(x).
2. Refine T so it is smooth inside regions but keeps strong edges
   (structure-aware smoothing, solved as one sparse linear system).
3. Gamma-correct T (T ** gamma) so the result is not over-brightened.
4. R = L / T, optionally followed by denoising, because brightening a dark
   photo also brightens its noise.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _gradient_weights(t0: np.ndarray, sigma: float = 3.0, eps: float = 1e-3):
    """LIME weight strategy 3: small weight across strong, consistent edges,
    so smoothing does not blur through them."""
    dx = np.diff(t0, axis=1, append=t0[:, -1:])
    dy = np.diff(t0, axis=0, append=t0[-1:, :])
    k = int(2 * round(3 * sigma) + 1)
    gx = cv2.GaussianBlur(dx, (k, k), sigma)
    gy = cv2.GaussianBlur(dy, (k, k), sigma)
    wx = cv2.GaussianBlur(np.ones_like(t0), (k, k), sigma) / (np.abs(gx) + eps)
    wy = cv2.GaussianBlur(np.ones_like(t0), (k, k), sigma) / (np.abs(gy) + eps)
    return wx / (np.abs(dx) + eps), wy / (np.abs(dy) + eps)


def refine_illumination(t0: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Solve (I + alpha * sum_d D_d^T W_d D_d) t = t0 (the sped-up LIME solver)."""
    h, w = t0.shape
    n = h * w
    wx, wy = _gradient_weights(t0)
    idx = np.arange(n).reshape(h, w)
    pairs = [
        (idx[:, :-1], idx[:, 1:], wx[:, :-1]),   # each pixel and its right neighbour
        (idx[:-1, :], idx[1:, :], wy[:-1, :]),   # each pixel and the one below
    ]
    rows, cols, vals = [], [], []
    for here, nb, wgt in pairs:
        a, b, wv = here.ravel(), nb.ravel(), alpha * wgt.ravel()
        # the term wv * (t_a - t_b)^2 adds this 2x2 block to the matrix
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [wv, wv, -wv, -wv]
    lap = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(n, n))
    system = sparse.identity(n, format="csr") + lap
    return spsolve(system, t0.ravel()).reshape(h, w)


def enhance(bgr: np.ndarray, gamma: float = 0.6, alpha: float = 0.15,
            denoise: bool = True, solve_size: int = 480) -> dict:
    """Brighten an 8-bit BGR low-light photo. Returns the result and maps."""
    img = bgr.astype(np.float32) / 255.0
    t0 = img.max(axis=2)
    # the sparse solve is done at reduced size (illumination is smooth anyway)
    h, w = t0.shape
    s = min(1.0, solve_size / max(h, w))
    small = cv2.resize(t0, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    t_small = refine_illumination(small, alpha)
    t = cv2.resize(t_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.clip(t, 1e-3, 1.0) ** gamma
    r = np.clip(img / t[..., None], 0, 1)
    out = (r * 255).astype(np.uint8)
    if denoise:
        out = cv2.fastNlMeansDenoisingColored(out, None, 5, 5, 7, 21)
    return {"result": out, "illumination_initial": t0, "illumination": t}


def enhance_dual(bgr: np.ndarray, gamma: float = 0.6, alpha: float = 0.15,
                 denoise: bool = True) -> dict:
    """DUAL variant (Zhang et al. 2019): also run LIME on the inverted image to
    fix over-exposed parts, then blend the two by how well-exposed each pixel is."""
    under = enhance(bgr, gamma, alpha, denoise=False)["result"]
    over = 255 - enhance(255 - bgr, gamma, alpha, denoise=False)["result"]
    stack = [bgr, under, over]
    weights = []
    for im in stack:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        weights.append(np.exp(-((g - 0.5) ** 2) / (2 * 0.2**2)) + 1e-6)   # well-exposedness
    wsum = sum(weights)
    fused = sum(w[..., None] * im.astype(np.float32) for w, im in zip(weights, stack)) / wsum[..., None]
    out = np.clip(fused, 0, 255).astype(np.uint8)
    if denoise:
        out = cv2.fastNlMeansDenoisingColored(out, None, 5, 5, 7, 21)
    return {"result": out}
