"""Видео бүр аль алхам хүртэл боловсруулагдсаныг харуулна.

  python status.py
"""
import argparse

from common import all_video_ids, data_root, eaf_path, interim_dir, raw_dir, read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", action="append", help="дата хавтас; хэд хэдэн удаа өгч болно")
    args = ap.parse_args()
    roots = [data_root(r) for r in (args.root or [None])]
    pairs = [(r, v) for r in roots for v in all_video_ids(r)]
    if not pairs:
        print(f"{', '.join(map(str, roots))} дотор видео алга. download.py-оор эхэлнэ үү.")
        return
    print(f"{'video_id':42} {'мин':>5}  татсан crop pose eaf  гар%  дохиоч")
    total = 0
    for root, vid in pairs:
        meta = read_json(raw_dir(root, vid) / "source.json", {})
        d = interim_dir(root, vid)
        q = read_json(d / "quality.json", {})
        mark = lambda p: "  ✔ " if p.exists() else "  · "
        mins = meta.get("duration_s", 0) / 60
        total += mins
        hands = f"{q['any_hand']:.0%}" if q else "-"
        print(f"{vid:42} {mins:5.1f}  {mark(raw_dir(root, vid) / 'video.mp4')}  {mark(d / 'crop.mp4')}"
              f"{mark(d / 'pose' / 'full.pose')}{mark(eaf_path(root, vid))} {hands:>5}  {meta.get('signer_id') or '?'}")
    print(f"\nНийт {len(pairs)} видео, {total / 60:.1f} цаг")


if __name__ == "__main__":
    main()
