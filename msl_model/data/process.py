"""Позын урьдчилсан боловсруулалт: дутуу кадр нөхөх, мөрөөр нормчлох, 1€ шүүлтүүр."""
import math

import numpy as np

from .keypoints import HAND_L, HAND_R, L_SHOULDER, N_POINTS, R_SHOULDER

GROUPS = [HAND_R, HAND_L, list(range(0, 8)), list(range(50, 110))]


def fill_short_gaps(xyz, valid, max_gap=5):
    """Бүлэг бүрт (гар, бие, нүүр) max_gap-аас богино тасалдлыг шугаман интерполяцаар нөхнө.
    xyz (T,P,3), valid (T,P) bool. Шинэ (xyz, valid) буцаана."""
    xyz, valid = xyz.copy(), valid.copy()
    T = len(xyz)
    for g in GROUPS:
        # бүлэгт нэг ч цэг илэрсэн бол бүхэлд нь илэрсэн гэж үзнэ (MediaPipe гарыг бүтнээр нь өгдөг)
        ok = valid[:, g].any(1)
        t = 0
        while t < T:
            if ok[t]:
                t += 1
                continue
            s = t
            while t < T and not ok[t]:
                t += 1
            e = t  # [s, e) тасалдал
            if s > 0 and e < T and (e - s) <= max_gap:
                a, b = xyz[s - 1, g], xyz[e, g]
                for k in range(s, e):
                    w = (k - s + 1) / (e - s + 1)
                    xyz[k, g] = (1 - w) * a + w * b
                valid[s:e, g] = True
    return xyz, valid


def shoulder_normalize(xyz, valid, scale=None):
    """Мөрний дунд цэгийг эх болгож, өгүүлбэрийн мөрний өргөний медианаар хуваана."""
    ls, rs = xyz[:, L_SHOULDER], xyz[:, R_SHOULDER]
    ok = valid[:, L_SHOULDER] & valid[:, R_SHOULDER]
    center = (ls + rs) / 2
    if ok.any():
        idx = np.where(ok)[0]
        # илрээгүй кадрын төвийг хамгийн ойр илэрсэн кадраас авна
        near = idx[np.clip(np.searchsorted(idx, np.arange(len(xyz))), 0, len(idx) - 1)]
        center = np.where(ok[:, None], center, center[near])
        if scale is None:
            w = np.linalg.norm((ls - rs)[ok, :2], axis=-1)
            scale = float(np.median(w)) if len(w) else 1.0
    else:
        center = np.zeros_like(center)
        scale = scale or 1.0
    scale = max(scale, 1e-6)
    out = (xyz - center[:, None, :]) / scale
    out[~valid] = 0.0
    return out.astype(np.float32), scale


class OneEuro:
    """1€ шүүлтүүр (Casiez нар, 2012), бүх координат дээр зэрэг."""

    def __init__(self, freq=25.0, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * self.freq)

    def __call__(self, x, valid=None):
        """x (T, D), valid (T, D) bool эсвэл None. Илрээгүй кадр дээр шүүлтүүрийг шинээр эхлүүлнэ."""
        x = np.asarray(x, dtype=np.float32)
        T = len(x)
        out = np.empty_like(x)
        if T == 0:
            return out
        if valid is None:
            valid = np.ones_like(x, dtype=bool)
        prev = x[0].copy()
        dprev = np.zeros_like(prev)
        a_d = self._alpha(self.d_cutoff)
        out[0] = x[0]
        for t in range(1, T):
            dx = (x[t] - prev) * self.freq
            dhat = a_d * dx + (1 - a_d) * dprev
            cutoff = self.min_cutoff + self.beta * np.abs(dhat)
            tau = 1.0 / (2 * math.pi * cutoff)
            a = 1.0 / (1.0 + tau * self.freq)
            xhat = a * x[t] + (1 - a) * prev
            restart = ~(valid[t] & valid[t - 1])
            xhat = np.where(restart, x[t], xhat)
            dhat = np.where(restart, 0.0, dhat)
            out[t] = xhat
            prev, dprev = xhat, dhat
        return out


def process_sequence(xyz, conf, fps=25, smooth=True, max_gap=5):
    """(T,110,3), (T,110) -> нормчилсон (T,110,3) float32, маск (T,110) bool, мөрний өргөн."""
    valid = conf > 0
    xyz, valid = fill_short_gaps(xyz, valid, max_gap)
    xyz, scale = shoulder_normalize(xyz, valid)
    if smooth and len(xyz) > 1:
        T = len(xyz)
        flat = xyz.reshape(T, -1)
        vmask = np.repeat(valid, 3, axis=1)
        flat = OneEuro(freq=fps)(flat, vmask)
        xyz = flat.reshape(T, N_POINTS, 3)
        xyz[~valid] = 0.0
    return xyz.astype(np.float32), valid, scale
