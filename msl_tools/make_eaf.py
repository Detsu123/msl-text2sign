"""АЛХАМ 4. ELAN тэмдэглэгээний файл (.eaf) үүсгэх.

  python make_eaf.py mnb_tsagiin_khurd_20240315_001
  python make_eaf.py mnb_tsagiin_khurd_20240315_001 --srt asr.srt --shift 1.5
  python make_eaf.py maamuu_20050322_001 --auto --force   # гарын хөдөлгөөнөөс хоосон хайрцаг үүсгэх

--auto: pose/full.pose-оос хэлмэрчийн гар хөдөлж буй хэсгүүдийг олж text_mn-д
ХООСОН хайрцаг болгож оруулна. Хүн зөвхөн текстээ бичнэ (хадмал, ASR-ыг үл тооно).

Хадмал (subtitles.srt) эсвэл ASR (asr.srt) байвал text_mn tier-т өгүүлбэрүүдийг
урьдчилж бөглөнө. --shift: хэлмэрч дуунаас хэдэн секунд хоцордог (default 1.0).
Үр дүн: 02_annotations/<source>/<video_id>.eaf  -> ELAN-аар нээнэ.
"""
import argparse
import os
import re
from pathlib import Path

import pympi

from common import TIERS, data_root, die, eaf_path, interim_dir, ok, raw_dir, read_json

TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def read_srt(path: Path):
    items, cur = [], None
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        m = TS.search(line)
        if m:
            g = list(map(int, m.groups()))
            s = ((g[0] * 60 + g[1]) * 60 + g[2]) * 1000 + g[3]
            e = ((g[4] * 60 + g[5]) * 60 + g[6]) * 1000 + g[7]
            cur = [s, e, []]
            items.append(cur)
        elif line.strip() and cur is not None and not line.strip().isdigit():
            cur[2].append(re.sub(r"<[^>]+>", "", line.strip()))
        elif not line.strip():
            cur = None
    return [(s, e, " ".join(t)) for s, e, t in items if t]


def auto_segments(pose_file: Path, sens=1.0, min_gap=0.5, min_len=0.8, max_len=10.0):
    """Гарын хөдөлгөөнөөс өгүүлбэрийн (эхлэл_ms, төгсгөл_ms) жагсаалт гаргана."""
    import numpy as np
    from pose_format import Pose

    with open(pose_file, "rb") as f:
        pose = Pose.read(f.read())
    fps = float(pose.body.fps)
    xy = np.asarray(pose.body.data.filled(np.nan))[:, 0, :, :2].astype(float)
    conf = np.asarray(pose.body.confidence)[:, 0, :]
    idx = lambda comp, pt: pose.header._get_point_index(comp, pt)
    sh_l, sh_r = idx("POSE_LANDMARKS", "LEFT_SHOULDER"), idx("POSE_LANDMARKS", "RIGHT_SHOULDER")
    shoulder_w = np.nanmedian(np.linalg.norm(xy[:, sh_l] - xy[:, sh_r], axis=1))
    shoulder_y = np.nanmedian((xy[:, sh_l, 1] + xy[:, sh_r, 1]) / 2)
    if not np.isfinite(shoulder_w) or shoulder_w < 1:
        die("pose дээр мөр олдсонгүй. Тайрсан хайрцаг хэлмэрчийг бүтэн багтааж байгаа эсэхийг шалгана уу.")

    n = len(xy)
    speed = np.zeros(n)
    raised = np.zeros(n, bool)
    for side in ("LEFT", "RIGHT"):
        w = idx("POSE_LANDMARKS", f"{side}_WRIST")
        hand = idx(f"{side}_HAND_LANDMARKS", "WRIST")
        p = np.where((conf[:, w] > 0.3)[:, None], xy[:, w], np.nan)
        v = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=1) / shoulder_w
        speed = np.maximum(speed, np.nan_to_num(v))
        # гар илэрсэн ба бэлхүүсээс дээш өргөсөн = дохиолж байна (хөдлөхгүй барьж байсан ч)
        raised |= (conf[:, hand] > 0) & (xy[:, w, 1] < shoulder_y + 1.3 * shoulder_w)
    k = max(1, int(0.4 * fps))
    smooth = np.convolve(speed, np.ones(k) / k, mode="same")
    active = (smooth > 0.012 / sens) | raised
    # жижиг завсрыг нөхөж, богино хэсгийг хаяна
    segs, start = [], None
    for i, a in enumerate(np.append(active, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start, i])
            start = None
    merged = []
    for s_, e_ in segs:
        if merged and s_ - merged[-1][1] < min_gap * fps:
            merged[-1][1] = e_
        else:
            merged.append([s_, e_])
    out = []
    for s_, e_ in merged:
        while e_ - s_ > max_len * fps:  # урт хэсгийг хамгийн удаан хөдөлгөөнтэй цэгээр хуваана
            lo, hi = s_ + int(3 * fps), s_ + int(max_len * fps)
            cut = lo + int(np.argmin(smooth[lo:hi]))
            out.append((s_, cut))
            s_ = cut
        out.append((s_, e_))
    return [(int(a * 1000 / fps), int(b * 1000 / fps)) for a, b in out if b - a >= min_len * fps]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--srt", help="өөр srt файл (default: subtitles.srt эсвэл asr.srt)")
    ap.add_argument("--shift", type=float, default=1.0, help="хэлмэрчийн хоцрогдол, сек")
    ap.add_argument("--auto", action="store_true", help="гарын хөдөлгөөнөөс хоосон хайрцаг үүсгэх (pose хэрэгтэй)")
    ap.add_argument("--sens", type=float, default=1.0, help="--auto мэдрэмж: их бол олон хайрцаг (жишээ 1.5), бага бол цөөн (0.7)")
    ap.add_argument("--force", action="store_true", help="байгаа .eaf-ийг дарж бичих (АНХААР: засвар устана)")
    ap.add_argument("--root")
    args = ap.parse_args()

    root = data_root(args.root)
    vid = args.video_id
    d = interim_dir(root, vid)
    video = d / "crop.mp4"
    if not video.exists():
        die("crop.mp4 алга. Эхлээд crop.py ажиллуулна уу.")
    out = eaf_path(root, vid)
    if out.exists() and not args.force:
        die(f"{out} аль хэдийн байна. Хүний засварыг устгахгүйн тулд зогслоо (--force).")

    eaf = pympi.Elan.Eaf(author="msl_tools")
    eaf.remove_tier("default")
    for t in TIERS:
        eaf.add_tier(t)
    out.parent.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(video, out.parent).replace("\\", "/")
    eaf.add_linked_file(video.resolve().as_uri(), relpath=rel, mimetype="video/mp4")
    wav = d / "audio.wav"
    if wav.exists():  # ELAN дээр дууны долгион харагдана
        rel_wav = os.path.relpath(wav, out.parent).replace("\\", "/")
        eaf.add_linked_file(wav.resolve().as_uri(), relpath=rel_wav, mimetype="audio/x-wav")

    crop = read_json(d / "crop.json", {})
    offset_ms = int((crop.get("start_s") or 0) * 1000)
    srt = Path(args.srt) if args.srt else None
    if srt is None:
        for cand in (raw_dir(root, vid) / "subtitles.srt", d / "asr.srt"):
            if cand.exists():
                srt = cand
                break
    n = 0
    if args.auto:
        pose_file = d / "pose" / "full.pose"
        if not pose_file.exists():
            die("pose/full.pose алга. Эхлээд extract_pose.py ажиллуулна уу.")
        segs = auto_segments(pose_file, sens=args.sens)
        for s2, e2 in segs:
            eaf.add_annotation("text_mn", s2, e2, "")
        total = sum(e - s for s, e in segs) / 1000
        print(f"  Гарын хөдөлгөөнөөс {len(segs)} хоосон хайрцаг text_mn-д орлоо (нийт {total:.0f} сек)")
        srt = None
    elif srt:
        # хадмал түүхий видеоны цагтай -> crop эхлэлийг хасна. asr.srt аль хэдийн crop-ын цагтай.
        base = 0 if srt.name == "asr.srt" else offset_ms
        shift = int(args.shift * 1000)
        for s, e, text in read_srt(srt):
            s2, e2 = s - base + shift, e - base + shift
            if e2 <= 0 or e2 - s2 < 300:
                continue
            eaf.add_annotation("text_mn", max(0, s2), e2, text)
            n += 1
        print(f"  {srt.name}-ээс {n} өгүүлбэр text_mn-д орлоо (+{args.shift} сек)")
    if out.exists():  # хуучин файлыг цагтай нөөц болгоно (pympi-ийн .bak Windows дээр давхардаж алддаг)
        import time
        out.rename(out.with_name(f"{out.stem}.{time.strftime('%Y%m%d_%H%M%S')}.bak"))
    eaf.to_file(str(out))
    ok(f"ELAN файл: {out}")


if __name__ == "__main__":
    main()
