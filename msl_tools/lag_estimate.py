"""Хэлмэрч дуунаас хэдэн секунд хоцорч байгааг автоматаар тооцоолно.

asr.srt-ийн яриа (кадр бүрт 0/1) болон pose-ийн гарын хөдөлгөөний хурдны хоорондох
хамаарлыг 0..--max сек хоцрогдлоор шалгаж, хамгийн их таарсныг make_eaf.py --shift-д санал болгоно.

  python lag_estimate.py munkh_tunkh_20201025_001
"""
import argparse
import re

import numpy as np
from pose_format import Pose

from common import data_root, interim_dir

WRISTS = ("LEFT_WRIST", "RIGHT_WRIST")


def srt_times(text):
    rx = r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)\s*\n(.*)"
    for m in re.finditer(rx, text):
        g = [int(x) for x in m.groups()[:8]]
        if m.group(9).strip():
            yield g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000, g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000


def hand_speed(pose):
    i, cols = 0, []
    for c in pose.header.components:
        for p in c.points:
            if c.name == "POSE_LANDMARKS" and p in WRISTS:
                cols.append(i)
            i += 1
    xy = pose.body.data[:, 0, cols, :2]
    conf = pose.body.confidence[:, 0, cols]
    xy = np.ma.filled(xy, np.nan).astype(float)
    xy[conf <= 0] = np.nan
    v = np.linalg.norm(np.diff(xy, axis=0), axis=-1)       # (кадр-1, 2)
    v = np.nan_to_num(v, nan=0.0).sum(axis=1)
    v = np.concatenate([[0.0], v])
    k = max(1, int(pose.body.fps * 0.5))                    # 0.5 сек гөлгөршүүлэлт
    v = np.convolve(v, np.ones(k) / k, mode="same")
    present = (conf > 0).any(axis=1)
    return v, present


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--srt", help="default: 01_interim/.../asr.srt")
    ap.add_argument("--max", type=float, default=5.0, help="шалгах хамгийн их хоцрогдол, сек")
    ap.add_argument("--root")
    a = ap.parse_args()
    d = interim_dir(data_root(a.root), a.video_id)
    pose = Pose.read((d / "pose" / "full.pose").read_bytes())
    fps = float(pose.body.fps)
    v, present = hand_speed(pose)
    n = len(v)
    speech = np.zeros(n)
    srt = open(a.srt or d / "asr.srt", encoding="utf-8-sig").read()
    for s, e in srt_times(srt):
        speech[int(s * fps):min(n, int(e * fps))] = 1.0
    if speech.sum() == 0:
        raise SystemExit("asr.srt-д текст алга")

    best, res = None, []
    for lag_f in range(0, int(a.max * fps) + 1, max(1, int(fps / 10))):
        sp = speech[: n - lag_f] if lag_f else speech
        hv = v[lag_f:]
        m = present[lag_f:]                                  # хэлмэрч харагдаж байгаа кадрууд л
        if m.sum() < fps * 30:
            continue
        r = np.corrcoef(sp[m], hv[m])[0, 1]
        res.append((lag_f / fps, r))
        if best is None or r > best[1]:
            best = (lag_f / fps, r)
    if best is None:
        raise SystemExit("Хэлмэрч харагдах кадр хэт цөөн")
    for lag, r in res[:: max(1, len(res) // 10)]:
        bar = "#" * int(max(0.0, r) * 100)
        print(f"  {lag:4.1f}s  r={r:+.3f}  {bar}")
    print(f"\nХамгийн тохирох хоцрогдол: {best[0]:.1f} сек (r={best[1]:+.3f})")
    if best[1] < 0.1:
        print("  ⚠ Хамаарал сул байна. Үр дүнг ELAN дээр нүдээр шалгаарай.")
    print(f"  python msl_tools\\make_eaf.py {a.video_id} --shift {best[0]:.1f} --force")


if __name__ == "__main__":
    main()
