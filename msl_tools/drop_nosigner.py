"""Хэлмэрч харагдахгүй (pose-д нүүр илрээгүй) хугацааны өгүүлбэрүүдийг asr.srt-ээс хасна.

Өгүүлбэрийн [эхлэл+shift, төгсгөл+shift] хугацааны --keep (default 0.5)-аас бага хэсэгт
хэлмэрч харагдаж байвал хасна. Эх файлыг asr_full.srt болгон нөөцөлнө (дахин ажиллуулахад түүнээс уншина).
Дараа нь make_eaf.py --force ажиллуулна.

  python drop_nosigner.py munkh_tunkh_20201025_001
"""
import argparse
import re

from pose_format import Pose

from common import data_root, interim_dir

RX = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def sec(g):
    return int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--shift", type=float, default=1.0, help="make_eaf.py-д өгөх shift-тэй ижил")
    ap.add_argument("--keep", type=float, default=0.5, help="хэлмэрч харагдах хамгийн бага хувь")
    ap.add_argument("--from", dest="t_from", default="0", help="үүнээс өмнөх мөрийг хасна (сек эсвэл мм:сс)")
    ap.add_argument("--to", dest="t_to", default="", help="үүнээс хойших мөрийг хасна (сек эсвэл мм:сс)")
    ap.add_argument("--root")
    a = ap.parse_args()
    ts = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":")))) if x else float("inf")
    t_from, t_to = ts(a.t_from), ts(a.t_to)
    d = interim_dir(data_root(a.root), a.video_id)
    full, out = d / "asr_full.srt", d / "asr.srt"
    if not full.exists():
        out.replace(full)
    pose = Pose.read((d / "pose" / "full.pose").read_bytes())
    conf = pose.body.confidence[:, 0, :]
    i, idx = 0, {}
    for c in pose.header.components:
        idx[c.name] = slice(i, i + len(c.points)); i += len(c.points)
    face = (conf[:, idx["FACE_LANDMARKS"]] > 0).any(axis=1)
    fps, n = float(pose.body.fps), len(face)

    blocks = [b for b in re.split(r"\n\s*\n", full.read_text(encoding="utf-8-sig").strip()) if b.strip()]
    kept, dropped = [], 0
    for b in blocks:
        m = RX.search(b)
        if not m:
            continue
        s, e = sec(m.groups()[:4]), sec(m.groups()[4:])
        a_f, b_f = int((s + a.shift) * fps), min(n, max(int((e + a.shift) * fps), int((s + a.shift) * fps) + 1))
        frac = float(face[a_f:b_f].mean()) if a_f < n else 0.0
        if frac >= a.keep and s >= t_from and e <= t_to:
            text = b[m.end():].strip()
            kept.append(f"{len(kept) + 1}\n{m.group(0)}\n{text}\n")
        else:
            dropped += 1
    out.write_text("\n".join(kept), encoding="utf-8")
    print(f"  {len(kept)} мөр үлдлээ, {dropped} мөр хасагдлаа (хэлмэрчгүй) -> {out}")
    print(f"  Дараа нь: python msl_tools\\make_eaf.py {a.video_id} --shift {a.shift} --force")


if __name__ == "__main__":
    main()
