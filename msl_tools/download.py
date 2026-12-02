"""АЛХАМ 1. Видео татах эсвэл компьютероос импортлох.

Жишээ:
  python download.py --source mnb_tsagiin_khurd --date 20240315 --url "https://www.youtube.com/watch?v=..."
  python download.py --source maamuu --date 20230101 --file "D:/Downloads/maamuu_ep3.mp4"
  python download.py --source msl_dataset --date 20250110 --dir "D:/MSL_dataset/videos"
"""
import argparse
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

from common import (SOURCES, data_root, die, ok, probe, raw_dir, require_ffmpeg,
                    run, sha256, write_json)

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"}


def next_video_id(root: Path, source: str, date: str) -> str:
    base = root / "00_raw" / source
    n = 1
    while (base / f"{source}_{date}_{n:03d}").exists():
        n += 1
    return f"{source}_{date}_{n:03d}"


def save_meta(root, video_id, source, args, origin):
    d = raw_dir(root, video_id)
    video = d / "video.mp4"
    meta = {
        "video_id": video_id,
        "source": source,
        "origin": origin,
        "title": args.title or "",
        "signer_id": args.signer or "",
        "added_by": args.who or "",
        "added_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sha256": sha256(video),
        **probe(video),
    }
    write_json(d / "source.json", meta)
    ok(f"{video_id} бэлэн: {d}  ({meta['duration_s'] / 60:.1f} мин)")


def import_file(root, source, date, path: Path, args):
    video_id = next_video_id(root, source, date)
    d = raw_dir(root, video_id)
    d.mkdir(parents=True)
    out = d / "video.mp4"
    if path.suffix.lower() == ".mp4":
        shutil.copy2(path, out)
    else:  # mp4 биш бол чанар алдагдахгүйгээр mp4 болгоно
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-crf", "18",
             "-c:a", "aac", out])
    for ext in (".srt", ".vtt"):  # ижил нэртэй хадмал байвал хамт авна
        sub = path.with_suffix(ext)
        if sub.exists():
            shutil.copy2(sub, d / f"subtitles{ext}")
    save_meta(root, video_id, source, args, {"type": "file", "path": str(path)})


def download_url(root, source, date, url, args):
    video_id = next_video_id(root, source, date)
    d = raw_dir(root, video_id)
    d.mkdir(parents=True)
    cmd = [sys.executable, "-m", "yt_dlp", url,
           "-f", "bv*[height<=720][vcodec^=avc1]+ba/bv*[height<=720]+ba/b[height<=720]/b",  # H.264-ийг түрүүлж (AV1-г OpenCV уншдаггүй)
           "--merge-output-format", "mp4",
           "--write-subs", "--write-auto-subs", "--sub-langs", "mn.*,mn-orig",
           "--convert-subs", "srt",
           "--remote-components", "ejs:github",  # YouTube-ийн JS шалгалтыг deno-оор тайлна
           "-o", str(d / "video.%(ext)s")]
    if args.browser:  # браузерт нэвтэрсэн YouTube эрхээр татах
        cmd += ["--cookies-from-browser", args.browser]
    if args.start or args.end:
        cmd += ["--download-sections", f"*{args.start or '0'}-{args.end or 'inf'}"]
    print("  $", " ".join(cmd))
    if subprocess.run(cmd).returncode != 0 or not (d / "video.mp4").exists():
        shutil.rmtree(d, ignore_errors=True)
        die("Татаж чадсангүй. Холбоосоо шалгаад дахин оролдоно уу.")
    subs = sorted(d.glob("video*.srt"), key=lambda f: ("auto" in f.name.lower(), len(f.name)))
    if subs:
        subs[0].rename(d / "subtitles.srt")
        print(f"  Хадмал олдлоо: {subs[0].name} -> subtitles.srt")
    else:
        print("  ⚠ Хадмал олдсонгүй. asr.py-гаар текст гаргана.")
    save_meta(root, video_id, source, args, {"type": "url", "url": url})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=SOURCES, help="эх сурвалж")
    ap.add_argument("--date", required=True, help="нэвтрүүлгийн огноо YYYYMMDD (мэдэхгүй бол татсан огноо)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url", help="YouTube/Facebook/вэб холбоос")
    g.add_argument("--file", help="компьютер дээрх нэг видео файл")
    g.add_argument("--dir", help="хавтас доторх бүх видеог импортлох")
    ap.add_argument("--start", help="зөвхөн энэ хугацаанаас (жишээ 00:05:00), --url үед")
    ap.add_argument("--end", help="энэ хугацаа хүртэл (жишээ 00:25:00), --url үед")
    ap.add_argument("--browser", help="YouTube 'not available' гэвэл: firefox, chrome, edge (тухайн браузерт YouTube нээлттэй байх)")
    ap.add_argument("--signer", help="хэлмэрч/дохиочийн ID, жишээ signer_001")
    ap.add_argument("--title", help="тайлбар, жишээ 'Цагийн хүрд 2024-03-15'")
    ap.add_argument("--who", help="татсан хүний нэр")
    ap.add_argument("--root", help="дата хавтас (default: ./msl-data)")
    args = ap.parse_args()

    if len(args.date) != 8 or not args.date.isdigit():
        die("--date нь YYYYMMDD хэлбэртэй байна. Жишээ: 20240315")
    require_ffmpeg()
    root = data_root(args.root)

    if args.url:
        download_url(root, args.source, args.date, args.url, args)
    elif args.file:
        p = Path(args.file).expanduser()
        if not p.exists():
            die(f"Файл олдсонгүй: {p}")
        import_file(root, args.source, args.date, p, args)
    else:
        files = sorted(p for p in Path(args.dir).expanduser().rglob("*") if p.suffix.lower() in VIDEO_EXT)
        if not files:
            die("Хавтаст видео файл олдсонгүй.")
        for p in files:
            print(f"\n→ {p.name}")
            args.title = args.title or p.stem
            import_file(root, args.source, args.date, p, args)
            args.title = None


if __name__ == "__main__":
    main()
