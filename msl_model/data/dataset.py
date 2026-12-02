"""Сургалтын өгөгдөл ачаалах: стандартчлал, баяжуулалт, цонх, багц."""
import math

import numpy as np

from .keypoints import HAND_L, HAND_R, N_POINTS


class Standardizer:
    def __init__(self, stats_path):
        s = np.load(stats_path)
        self.mean = s["mean"].astype(np.float32)
        self.std = s["std"].astype(np.float32)

    def __call__(self, xyz, mask):
        """(T,110,3), (T,110) -> (T,330) стандартчилсан, илрээгүй цэг 0."""
        x = (xyz.reshape(len(xyz), -1) - self.mean) / self.std
        m = np.repeat(mask, 3, axis=1)
        return np.where(m, x, 0.0).astype(np.float32), m

    def inverse(self, x):
        """(T,330) -> (T,110,3) мөрөөр нормчилсон координат."""
        return (x * self.std + self.mean).reshape(len(x), N_POINTS, 3)


def resample(xyz, mask, factor):
    """Хурдыг factor дахин өөрчлөх (factor>1 бол богиносно)."""
    T = len(xyz)
    n = max(2, int(round(T / factor)))
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0)[:, None, None]
    out = xyz[i0] * (1 - w) + xyz[i1] * w
    m = mask[i0] & mask[i1]
    return out.astype(np.float32), m


def augment(xyz, mask, rng, cfg):
    """Өгүүллийн VIII бүлгийн 4-р хэсэг. Толин тусгал хэрэглэхгүй."""
    if cfg.get("speed", 0.1) > 0:
        f = rng.uniform(1 - cfg.get("speed", 0.1), 1 + cfg.get("speed", 0.1))
        xyz, mask = resample(xyz, mask, f)
    sc = rng.uniform(1 - cfg.get("scale", 0.05), 1 + cfg.get("scale", 0.05))
    ang = math.radians(rng.uniform(-cfg.get("rotate_deg", 5), cfg.get("rotate_deg", 5)))
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    xyz = (xyz @ rot.T) * sc
    xyz = xyz + rng.normal(0, cfg.get("noise", 0.005), xyz.shape).astype(np.float32)
    xyz[~mask] = 0.0
    return xyz.astype(np.float32), mask


def hide_hand(x, rng, max_frames=3):
    """Оролтод (стандартчилсны дараа) санамсаргүй 1-3 кадрт нэг гарыг нууна."""
    T = len(x)
    if T < 2:
        return x
    x = x.copy()
    hand = HAND_R if rng.random() < 0.5 else HAND_L
    cols = np.concatenate([[3 * p, 3 * p + 1, 3 * p + 2] for p in hand])
    k = rng.integers(1, max_frames + 1)
    t = rng.integers(0, max(1, T - k))
    x[t:t + k, cols] = 0.0
    return x


class WindowSampler:
    """VQ-VAE-д: олон дарааллаас уртаар нь жигнэж 64 кадрын санамсаргүй цонх сонгоно."""

    def __init__(self, sources, std, window=64, aug_cfg=None, seed=0, min_len=16):
        # sources: [(Store, [индексүүд])]
        self.items = []
        for store, idxs in sources:
            for i in idxs:
                L = store.rows[i]["length"]
                if L >= min_len:
                    self.items.append((store, i, L))
        if not self.items:
            raise SystemExit("VQ-VAE-д сургах дараалал алга")
        lens = np.array([L for _, _, L in self.items], np.float64)
        self.p = lens / lens.sum()
        self.std, self.window, self.aug = std, window, aug_cfg
        self.rng = np.random.default_rng(seed)
        self.total_frames = int(lens.sum())

    def sample(self, batch):
        W = self.window
        X = np.zeros((batch, W, 330), np.float32)
        M = np.zeros((batch, W, 330), bool)
        Xin = np.zeros_like(X)
        picks = self.rng.choice(len(self.items), size=batch, p=self.p)
        for b, k in enumerate(picks):
            store, i, L = self.items[k]
            need = int(W * 1.15) + 2 if self.aug else W
            start = int(self.rng.integers(0, max(1, L - need + 1)))
            xyz, mask = store.get(i, start, min(need, L - start))
            if self.aug:
                xyz, mask = augment(xyz, mask, self.rng, self.aug)
            xyz, mask = xyz[:W], mask[:W]
            x, m = self.std(xyz, mask)
            X[b, :len(x)], M[b, :len(x)] = x, m
            Xin[b, :len(x)] = hide_hand(x, self.rng) if self.aug else x
        return Xin, X, M


def length_buckets(lengths, batch_size, rng, max_tokens=None):
    """Ойролцоо урттай жишээнүүдийг нэг багцад (padding багасгах)."""
    order = np.argsort(np.array(lengths) + rng.uniform(0, 2, len(lengths)))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches
