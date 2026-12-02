"""YouTube авто хадмал (rolling captions)-ийг цэвэр өгүүлбэр болгоно.

  python clean_subs.py mnb_tsagiin_khurd_20261016_001

00_raw/<source>/<id>/subtitles.srt -ийг уншиж, давхардал ба жижиг шилжилтийн
cue-үүдийг арилгаад, цэвэр өгүүлбэрүүдийг буцааж бичнэ. Дараа нь make_eaf.py уншина.
Эх хувилбарыг subtitles.raw.srt болгон хадгална. Дахин ажиллуулахад raw-аас уншина.

YouTube хадмалын 2 орчим секундийн жижиг хэсгүүдийг өгүүлбэр болгон нэгтгэнэ:
цэг/асуултын тэмдэг дээр, 0.5 сек-ээс урт завсар дээр, эсвэл --max-sec хүрэхэд таслана.
--no-merge өгвөл нэгтгэхгүй.
"""
import argparse
import re

from common import data_root, die, ok, parse_time, raw_dir

SENT_END = re.compile(r"[.!?…]$")
TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def ms(h, m, s, x):
    return ((h * 60 + m) * 60 + s) * 1000 + x


def fmt(x):
    h, x = divmod(x, 3600000)
    m, x = divmod(x, 60000)
    s, x = divmod(x, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{x:03d}"


def clean(path):
    cues, cur = [], None
    for ln in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        m = TS.search(ln)
        if m:
            g = list(map(int, m.groups()))
            cur = [ms(*g[:4]), ms(*g[4:]), []]
            cues.append(cur)
        elif ln.strip() and cur is not None and not ln.strip().isdigit():
            cur[2].append(ln.strip())
    out = []
    for a, b, lines in cues:
        if b - a < 80 or not lines:          # жижиг шилжилтийн cue-г алгасна
            continue
        t = re.sub(r"\[[^\]]*\]", "", lines[-1])   # сүүлийн мөр = шинэ текст; [хөгжим] гэх мэтийг хасна
        t = re.sub(r"<[^>]+>", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            continue
        if out and (t.startswith(out[-1][2]) or out[-1][2].startswith(t)):
            if len(t) >= len(out[-1][2]):    # ургаж буй мөрийн хамгийн бүтэн хувилбарыг авна
                out[-1][2] = t
            out[-1][1] = b
            continue
        out.append([a, b, t])
    return out


def merge(rows, gap=500, min_ms=2000, max_ms=10000):
    """Жижиг хэсгүүдийг өгүүлбэр болгон нэгтгэнэ (хэлмэрчийн хоцрогдлын нөлөөг багасгана)."""
    words = []  # үг бүрийн цагийг мөр доторх байрлалаар нь ойролцоолно
    for a, b, t in rows:
        ws = t.split()
        step = (b - a) / len(ws)
        words += [[a + i * step, a + (i + 1) * step, w] for i, w in enumerate(ws)]
    out, cur = [], []
    for w in words:
        if cur and (w[0] - cur[-1][1] > gap or w[1] - cur[0][0] > max_ms):
            out.append(cur)
            cur = []
        cur.append(w)
        if SENT_END.search(w[2]) and cur[-1][1] - cur[0][0] >= min_ms:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [[round(c[0][0]), round(c[-1][1]), " ".join(w[2] for w in c)] for c in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--start", help="зөвхөн энэ хугацаанаас хойшхи хадмал (жишээ 00:01:00)")
    ap.add_argument("--end", help="зөвхөн энэ хугацаа хүртэлх хадмал (жишээ 00:06:00)")
    ap.add_argument("--no-merge", action="store_true", help="жижиг хэсгүүдийг нэгтгэхгүй")
    ap.add_argument("--max-sec", type=float, default=10.0, help="нэгтгэсэн өгүүлбэрийн дээд урт, сек")
    ap.add_argument("--root")
    args = ap.parse_args()
    root = data_root(args.root)
    srt = raw_dir(root, args.video_id) / "subtitles.srt"
    if not srt.exists():
        die(f"{srt} алга. Эхлээд хадмал татна уу.")
    raw = srt.with_name("subtitles.raw.srt")
    rows = clean(raw if raw.exists() else srt)  # дахин ажиллуулахад эх хадмалаас уншина
    if args.start or args.end:
        lo = int(parse_time(args.start) * 1000) if args.start else 0
        hi = int(parse_time(args.end) * 1000) if args.end else 10**12
        rows = [r for r in rows if r[1] > lo and r[0] < hi]
    if not rows:
        die("Цэвэрлэсний дараа өгүүлбэр үлдсэнгүй. subtitles.srt-ээ шалгана уу.")
    n_small = len(rows)
    if not args.no_merge:
        rows = merge(rows, max_ms=int(args.max_sec * 1000))
    if not raw.exists():
        srt.rename(raw)
    raw.with_name("subtitles.srt").write_text(
        "\n".join(f"{i}\n{fmt(a)} --> {fmt(b)}\n{t}\n" for i, (a, b, t) in enumerate(rows, 1)),
        encoding="utf-8")
    note = "" if args.no_merge else f" ({n_small} жижиг хэсгээс нэгтгэсэн)"
    ok(f"{len(rows)} цэвэр өгүүлбэр{note} -> subtitles.srt (эх хувь: subtitles.raw.srt)")


if __name__ == "__main__":
    main()
