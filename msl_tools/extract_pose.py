"""АЛХАМ 3. Тасдсан видеоноос бие, гар, нүүрний цэгүүдийг (pose) MediaPipe-аар гаргах.

  python extract_pose.py mnb_tsagiin_khurd_20240315_001
  python extract_pose.py --all          # pose гараагүй бүх видео
  python extract_pose.py --all --who Bat   # зөвхөн Bat-ийн татсан видео (дундын Drive дээр заавал)
Үр дүн: 01_interim/.../pose/full.pose  ба  quality.json
"""
import argparse
import os

import numpy as np

from common import all_video_ids, data_root, die, interim_dir, ok, raw_dir, read_json, write_json


def hand_face_quality(pose):
    """Кадр бүрт гар, нүүр илэрсэн эсэхийг тооцоолно."""
    conf = pose.body.confidence[:, 0, :]  # (кадр, цэг)
    idx, start = {}, 0
    for c in pose.header.components:
        idx[c.name] = slice(start, start + len(c.points))
        start += len(c.points)
    def present(name):
        return (conf[:, idx[name]] > 0).any(axis=1)
    lh, rh = present("LEFT_HAND_LANDMARKS"), present("RIGHT_HAND_LANDMARKS")
    face, body = present("FACE_LANDMARKS"), present("POSE_LANDMARKS")
    return {
        "frames": int(conf.shape[0]),
        "any_hand": round(float((lh | rh).mean()), 3) if len(conf) else 0.0,
        "left_hand": round(float(lh.mean()), 3) if len(conf) else 0.0,
        "right_hand": round(float(rh.mean()), 3) if len(conf) else 0.0,
        "face": round(float(face.mean()), 3) if len(conf) else 0.0,
        "body": round(float(body.mean()), 3) if len(conf) else 0.0,
    }


def process(root, video_id, workers, force):
    from pose_format import Pose
    from pose_format.bin.pose_estimation import pose_video

    d = interim_dir(root, video_id)
    video = d / "crop.mp4"
    out = d / "pose" / "full.pose"
    if not video.exists():
        print(f"  ⚠ {video_id}: crop.mp4 алга, алгаслаа (эхлээд crop.py)")
        return
    if out.exists() and not force:
        print(f"  • {video_id}: pose аль хэдийн байна, алгаслаа (--force дахин хийнэ)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n→ {video_id}")
    tmp = out.with_suffix(".tmp")
    pose_video(str(video), str(tmp), "mediapipe",
               additional_config={"model_complexity": 1}, progress=True, pose_workers=workers)
    os.replace(tmp, out)
    with open(out, "rb") as f:
        pose = Pose.read(f.read())
    q = hand_face_quality(pose)
    write_json(d / "quality.json", q)
    warn = "  ⚠ Гар бага илэрсэн, crop хайрцгаа шалгаарай!" if q["any_hand"] < 0.6 else ""
    print(f"  гар илэрсэн кадр {q['any_hand']:.0%}, нүүр {q['face']:.0%}{warn}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="зэрэг ажиллах тоо (CPU цөм их бол 2-4)")
    ap.add_argument("--force", action="store_true", help="байгаа pose-ийг дарж бичих")
    ap.add_argument("--who", help="зөвхөн энэ хүний татсан видео (download.py --who-тэй ижил нэр)")
    ap.add_argument("--root")
    args = ap.parse_args()
    root = data_root(args.root)
    ids = all_video_ids(root) if args.all else [args.video_id]
    if not ids or ids == [None]:
        die("video_id эсвэл --all өгнө үү.")
    if args.who:
        ids = [v for v in ids
               if (read_json(raw_dir(root, v) / "source.json", {}).get("added_by") or "").lower() == args.who.lower()]
        print(f"{args.who}-ийн видео: {len(ids)}")
    for vid in ids:
        process(root, vid, args.workers, args.force)
    ok("Pose гаргаж дууслаа.")


if __name__ == "__main__":
    main()
