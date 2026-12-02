"""АЛХАМ 6. ELAN + pose-оос сургалтын дата гаргах.

  python export.py
  python export.py --min-hands 0.7
  python export.py --root "G:/My Drive/MSL/msl-data" --root "H:/My Drive/MSL/msl-data" --out "D:/MSL_final"
    (хоёр Drive-ийн датаг нэгтгээд нэг газар гаргана)

Үр дүн (03_processed/):
  segments/<segment_id>.pose   өгүүлбэр бүрийн pose
  segments.jsonl               нэг мөр = нэг өгүүлбэр
  gloss_vocab.tsv              gloss бүрийн давтамж
  problems.txt                 асуудалтай мөрүүд (засах ёстой)
Хэдэн ч удаа дахин ажиллуулж болно: 03_processed-ийг шинээр бичнэ.
"""
import argparse
import collections
import json
import shutil

import pympi

from common import (FPS, all_video_ids, data_root, eaf_path, interim_dir, ok, raw_dir, read_json)


def overlapping(annos, s, e):
    """[s, e] хугацаатай давхацсан тэмдэглэгээнүүд (дунд цэг нь дотор нь орсон)."""
    return [a for a in annos if s <= (a[0] + a[1]) / 2 <= e]


def slice_pose(pose, s_ms, e_ms):
    from pose_format import Pose
    from pose_format.numpy import NumPyPoseBody
    fps = pose.body.fps
    a, b = int(s_ms / 1000 * fps), int(e_ms / 1000 * fps) + 1
    body = NumPyPoseBody(fps=fps, data=pose.body.data[a:b], confidence=pose.body.confidence[a:b])
    return Pose(pose.header, body)


def hands_ratio(pose):
    conf = pose.body.confidence[:, 0, :]
    idx, start = {}, 0
    for c in pose.header.components:
        idx[c.name] = slice(start, start + len(c.points))
        start += len(c.points)
    if len(conf) == 0:
        return 0.0, 0.0
    hands = (conf[:, idx["LEFT_HAND_LANDMARKS"]] > 0).any(1) | (conf[:, idx["RIGHT_HAND_LANDMARKS"]] > 0).any(1)
    face = (conf[:, idx["FACE_LANDMARKS"]] > 0).any(1)
    return round(float(hands.mean()), 3), round(float(face.mean()), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-hands", type=float, default=0.8, help="гар илэрсэн кадрын доод хувь")
    ap.add_argument("--min-sec", type=float, default=1.0)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--root", action="append", help="дата хавтас; хэд хэдэн удаа өгч болно")
    ap.add_argument("--out", help="гаралтын хавтас (default: эхний --root)")
    ap.add_argument("--no-seg-pose", action="store_true",
                    help="өгүүлбэр бүрийн .pose файл бичихгүй (prepare.py raw_roots-оос full.pose уншдаг тул диск хэмнэнэ)")
    args = ap.parse_args()

    from pose_format import Pose

    roots = [data_root(r) for r in (args.root or [None])]
    out = data_root(args.out or str(roots[0])) / "03_processed"
    if (out / "segments").exists():
        shutil.rmtree(out / "segments")
    (out / "segments").mkdir(parents=True, exist_ok=True)

    rows, problems = [], []
    vocab = collections.Counter()
    seen = set()
    for root, vid in [(r, v) for r in roots for v in all_video_ids(r)]:
        if vid in seen:
            problems.append(f"{vid}\t-\tижил нэртэй видео хоёр газар байна ({root}), алгаслаа")
            continue
        seen.add(vid)
        eaf_file = eaf_path(root, vid)
        pose_file = interim_dir(root, vid) / "pose" / "full.pose"
        if not eaf_file.exists() or not pose_file.exists():
            continue
        meta = read_json(raw_dir(root, vid) / "source.json", {})
        eaf = pympi.Elan.Eaf(str(eaf_file))
        tiers = eaf.get_tier_names()
        get = lambda t: sorted(eaf.get_annotation_data_for_tier(t)) if t in tiers else []
        texts = get("text_mn")
        rh, lh, mouth, nm = get("gloss_RH"), get("gloss_LH"), get("mouthing"), get("non_manual")
        try:
            if pose_file.stat().st_size < 1024:
                raise ValueError(f"файл хоосон ({pose_file.stat().st_size} байт)")
            with open(pose_file, "rb") as f:
                pose = Pose.read(f.read())
        except Exception as ex:
            print(f"⚠ {vid}: full.pose уншигдсангүй ({ex}), алгаслаа")
            problems.append(f"{vid}\t-\tfull.pose уншигдсангүй: {ex}")
            continue
        print(f"→ {vid}: {len(texts)} өгүүлбэр")

        for i, (s, e, text) in enumerate(texts, 1):
            seg_id = f"{vid}_s{i:04d}"
            text = (text or "").strip()
            dur = (e - s) / 1000
            if not text:
                problems.append(f"{seg_id}\t{s}ms\ttext_mn хоосон")
                continue
            if not args.min_sec <= dur <= args.max_sec:
                problems.append(f"{seg_id}\t{s}ms\tурт {dur:.1f}с ({args.min_sec}-{args.max_sec}с байх ёстой)")
                continue
            seg_pose = slice_pose(pose, s, e)
            if len(seg_pose.body.data) == 0:
                problems.append(f"{seg_id}\t{s}ms\tpose-д энэ хугацаа алга (crop/pose дахин шалгах)")
                continue
            hands, face = hands_ratio(seg_pose)
            glosses = [g.strip() for _, _, g in overlapping(rh, s, e) if g.strip()]
            vocab.update(glosses)
            row = {
                "segment_id": seg_id,
                "video_id": vid,
                "source": meta.get("source", ""),
                "signer_id": meta.get("signer_id", ""),
                "start_ms": s,
                "end_ms": e,
                "duration_s": round(dur, 2),
                "fps": FPS,
                "text_mn": text,
                "gloss": " ".join(glosses),
                "gloss_LH": " ".join(g.strip() for _, _, g in overlapping(lh, s, e) if g.strip()),
                "gloss_timed": [[a, b, g.strip()] for a, b, g in overlapping(rh, s, e) if g.strip()],
                "mouthing": " ".join(m for _, _, m in overlapping(mouth, s, e)),
                "non_manual": [[a, b, t] for a, b, t in overlapping(nm, s, e)],
                "has_gloss": bool(glosses),
                "hands_visible": hands,
                "face_visible": face,
                "usable": hands >= args.min_hands,
                "pose_file": f"segments/{seg_id}.pose",
            }
            if not row["usable"]:
                problems.append(f"{seg_id}\t{s}ms\tгар зөвхөн {hands:.0%} кадрт илэрсэн")
            if not args.no_seg_pose:
                with open(out / row["pose_file"], "wb") as f:
                    seg_pose.write(f)
            rows.append(row)

    with open(out / "segments.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "gloss_vocab.tsv", "w", encoding="utf-8") as f:
        f.write("gloss\tcount\n")
        for g, c in vocab.most_common():
            f.write(f"{g}\t{c}\n")
    (out / "problems.txt").write_text("\n".join(problems), encoding="utf-8")

    usable = [r for r in rows if r["usable"]]
    print(f"\nНийт {len(rows)} өгүүлбэр, үүнээс ашиглах боломжтой {len(usable)}, "
          f"gloss-той {sum(r['has_gloss'] for r in usable)}. Асуудал: {len(problems)} (problems.txt)")
    ok(f"Экспорт: {out}")


if __name__ == "__main__":
    main()
