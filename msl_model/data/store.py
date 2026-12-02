"""Бэлтгэсэн позыг дискэнд хадгалах энгийн формат.

<dir>/data.bin   float16 (N, 110, 3)   бүх дарааллыг үргэлжлүүлэн бичсэн
<dir>/mask.bin   uint8   (N, 110)      цэг илэрсэн эсэх
<dir>/index.jsonl                      мөр бүр: {"id", "offset", "length", ...}
"""
import json
from pathlib import Path

import numpy as np

from .keypoints import N_POINTS


class StoreWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.fd = open(self.path / "data.bin", "wb")
        self.fm = open(self.path / "mask.bin", "wb")
        self.rows, self.n = [], 0

    def add(self, xyz, mask, **meta):
        xyz = np.ascontiguousarray(xyz, dtype=np.float16)
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        assert xyz.shape[1:] == (N_POINTS, 3) and mask.shape == xyz.shape[:2]
        self.fd.write(xyz.tobytes())
        self.fm.write(mask.tobytes())
        self.rows.append({**meta, "offset": self.n, "length": int(len(xyz))})
        self.n += len(xyz)

    def close(self):
        self.fd.close()
        self.fm.close()
        with open(self.path / "index.jsonl", "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (self.path / "info.json").write_text(json.dumps({"frames": self.n, "items": len(self.rows)}), encoding="utf-8")
        return len(self.rows), self.n


class Store:
    def __init__(self, path):
        self.path = Path(path)
        info = json.loads((self.path / "info.json").read_text(encoding="utf-8"))
        n = info["frames"]
        self.data = np.memmap(self.path / "data.bin", dtype=np.float16, mode="r", shape=(max(n, 1), N_POINTS, 3))
        self.mask = np.memmap(self.path / "mask.bin", dtype=np.uint8, mode="r", shape=(max(n, 1), N_POINTS))
        self.rows = [json.loads(l) for l in (self.path / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.by_id = {r["id"]: i for i, r in enumerate(self.rows)}

    def __len__(self):
        return len(self.rows)

    def get(self, i, start=0, length=None):
        r = self.rows[i]
        length = r["length"] - start if length is None else length
        a = r["offset"] + start
        return np.asarray(self.data[a:a + length], dtype=np.float32), np.asarray(self.mask[a:a + length], dtype=bool)

    def to_memory(self):
        """Бүх өгөгдлийг RAM руу ачаалж хурдасгана (float16 хэвээр)."""
        self.data = np.array(self.data)
        self.mask = np.array(self.mask)
        return self

    @staticmethod
    def exists(path):
        return (Path(path) / "info.json").exists()
