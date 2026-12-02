"""Хэлмэрч (нүүр) илрээгүй хугацааны хэсгүүдийг жагсаана.  python pose_gaps.py <VID> [--min 2]"""
import argparse
from pose_format import Pose
from common import data_root, interim_dir

ap = argparse.ArgumentParser(); ap.add_argument("vid"); ap.add_argument("--min", type=float, default=2.0); ap.add_argument("--root")
a = ap.parse_args()
p = interim_dir(data_root(a.root), a.vid) / "pose" / "full.pose"
pose = Pose.read(p.read_bytes())
conf = pose.body.confidence[:, 0, :]
i, idx = 0, {}
for c in pose.header.components:
    idx[c.name] = slice(i, i + len(c.points)); i += len(c.points)
face = (conf[:, idx["FACE_LANDMARKS"]] > 0).any(axis=1)
fps = pose.body.fps
mm = lambda f: f"{int(f / fps // 60):02d}:{f / fps % 60:04.1f}"
gaps, s = [], None
for f, ok in enumerate(list(face) + [True]):
    if not ok and s is None: s = f
    if ok and s is not None:
        if (f - s) / fps >= a.min: gaps.append((s, f))
        s = None
tot = sum(e - s for s, e in gaps) / fps
print(f"Нүүр илрээгүй {len(gaps)} хэсэг, нийт {tot / 60:.1f} мин / {len(face) / fps / 60:.1f} мин:")
for s, e in gaps: print(f"  {mm(s)} - {mm(e)}  ({(e - s) / fps:.0f} сек)")
