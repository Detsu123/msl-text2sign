"""АЛХАМ 2. Хэлмэрчийн хэсгийг тасдах (crop), 25 fps болгох, дууг салгах.

1) Эхлээд урьдчилан харах зураг гаргана (координатын тортой):
     python crop.py mnb_tsagiin_khurd_20240315_001 --preview --time 120
   -> 01_interim/.../preview.jpg нээж хэлмэрчийн хайрцгийг (x, y, өргөн, өндөр) уншина.

2) Дараа нь тасдана:
     python crop.py mnb_tsagiin_khurd_20240315_001 --box 1380 560 520 520 --start 00:01:10 --end 00:24:30
   Нэг эх сурвалжийн хайрцаг үргэлж ижил бол хадгалж болно:
     python crop.py ... --box 1380 560 520 520 --save-preset mnb
     python crop.py mnb_tsagiin_khurd_20240316_001 --preset mnb
   Дохиоч бүтэн дэлгэцээр байвал (датасэт, өөрсдийн бичлэг):
     python crop.py msl_dataset_20250110_001 --full
"""
import argparse
from pathlib import Path

import cv2

from common import (CROP_HEIGHT, FPS, data_root, die, interim_dir, ok, parse_time, raw_dir,
                    read_json, require_ffmpeg, run, write_json)


def preview(video: Path, out: Path, t: float, box=None):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    good, frame = cap.read()
    cap.release()
    if not good:
        die("Энэ хугацаанд кадр уншиж чадсангүй. --time-ийг багасгаж үзнэ үү.")
    h, w = frame.shape[:2]
    for x in range(0, w, 100):
        cv2.line(frame, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.putText(frame, str(x), (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for y in range(0, h, 100):
        cv2.line(frame, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(frame, str(y), (2, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if box:
        x, y, bw, bh = box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    ok(f"Зураг: {out}  (видео {w}x{h})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--preview", action="store_true", help="тортой урьдчилан харах зураг гаргах")
    ap.add_argument("--time", default="60", help="preview авах хугацаа (сек эсвэл мм:сс)")
    ap.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="хэлмэрчийн хайрцаг")
    ap.add_argument("--preset", help="хадгалсан хайрцаг ашиглах")
    ap.add_argument("--save-preset", help="--box-ийг энэ нэрээр хадгалах")
    ap.add_argument("--full", action="store_true", help="тасдахгүй, бүтэн кадр")
    ap.add_argument("--start", help="эхлэх хугацаа (жишээ 00:01:10)")
    ap.add_argument("--end", help="дуусах хугацаа (жишээ 00:24:30)")
    ap.add_argument("--root", help="дата хавтас")
    args = ap.parse_args()

    require_ffmpeg()
    root = data_root(args.root)
    src = raw_dir(root, args.video_id) / "video.mp4"
    if not src.exists():
        die(f"Түүхий видео олдсонгүй: {src}. Эхлээд download.py ажиллуулна уу.")
    out_dir = interim_dir(root, args.video_id)
    presets_file = root / "crop_presets.json"
    presets = read_json(presets_file, {})

    box = args.box
    if args.preset:
        if args.preset not in presets:
            die(f"'{args.preset}' preset алга. Байгаа нь: {', '.join(presets) or 'хоосон'}")
        box = presets[args.preset]
    if args.save_preset:
        if not box:
            die("--save-preset-д --box хэрэгтэй.")
        presets[args.save_preset] = box
        write_json(presets_file, presets)
        print(f"Preset '{args.save_preset}' хадгалагдлаа: {box}")

    if args.preview:
        preview(src, out_dir / "preview.jpg", parse_time(args.time), box)
        return
    if not box and not args.full:
        die("--box, --preset эсвэл --full-ийн аль нэгийг өгнө үү. Эхлээд --preview хийж координат харна.")

    start, end = parse_time(args.start), parse_time(args.end)
    trim = []
    if start:
        trim += ["-ss", str(start)]
    if end:
        trim += ["-to", str(end)]

    vf = []
    if box:
        x, y, w, h = box
        vf.append(f"crop={w}:{h}:{x}:{y}")
    vf += [f"scale=-2:{CROP_HEIGHT}", f"fps={FPS}"]

    out_dir.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-loglevel", "error", "-stats", *trim, "-i", src,
         "-vf", ",".join(vf), "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
         "-c:a", "aac", "-b:a", "96k",
         out_dir / "crop.mp4"])
    # дууг тусад нь: ELAN-д долгион харуулах, ASR-д хэрэгтэй
    run(["ffmpeg", "-y", "-loglevel", "error", *trim, "-i", src,
         "-vn", "-ac", "1", "-ar", "16000", out_dir / "audio.wav"])
    write_json(out_dir / "crop.json", {
        "box": box, "full_frame": bool(args.full),
        "start_s": start or 0.0, "end_s": end, "fps": FPS, "height": CROP_HEIGHT,
    })
    preview(src, out_dir / "preview.jpg", (start or 0) + 5, box)
    ok(f"Тасдсан видео: {out_dir / 'crop.mp4'}. preview.jpg дээрх улаан хайрцгийг шалгаарай.")


if __name__ == "__main__":
    main()
