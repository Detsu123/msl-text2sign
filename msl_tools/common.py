"""Бүх скриптийн хуваалцдаг тохиргоо, туслах функцууд."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Эх сурвалжийн зөвшөөрөгдсөн нэрс. Шинэ эх сурвалж нэмэх бол энд нэмнэ.
SOURCES = ["mnb_tsagiin_khurd", "munkh_tunkh", "maamuu", "msl_dataset", "own_recording", "other"]

FPS = 25            # бүх видеог 25 кадр/сек болгоно
CROP_HEIGHT = 512   # тасдсан видеоны өндөр (пиксел)

# ELAN файлын tier-үүд
TIERS = ["text_mn", "gloss_RH", "gloss_LH", "mouthing", "non_manual", "notes"]

VIDEO_ID_RE = re.compile(r"^(?P<source>[a-z_]+)_(?P<date>\d{8})_(?P<num>\d{3})$")


def data_root(arg=None) -> Path:
    """Дата хавтасны зам: --root, MSL_DATA орчны хувьсагч, эсвэл ./msl-data"""
    root = Path(arg or os.environ.get("MSL_DATA", "msl-data")).expanduser().resolve()
    return root


def parse_video_id(video_id: str):
    m = VIDEO_ID_RE.match(video_id)
    if not m or m.group("source") not in SOURCES:
        die(f"Буруу video_id: '{video_id}'. Жишээ: mnb_tsagiin_khurd_20240315_001")
    return m.group("source")


def raw_dir(root: Path, video_id: str) -> Path:
    return root / "00_raw" / parse_video_id(video_id) / video_id


def interim_dir(root: Path, video_id: str) -> Path:
    return root / "01_interim" / parse_video_id(video_id) / video_id


def eaf_path(root: Path, video_id: str) -> Path:
    return root / "02_annotations" / parse_video_id(video_id) / f"{video_id}.eaf"


def all_video_ids(root: Path):
    base = root / "00_raw"
    if not base.exists():
        return []
    return sorted(p.name for p in base.glob("*/*") if p.is_dir() and VIDEO_ID_RE.match(p.name))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_ffmpeg():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            die(f"'{tool}' олдсонгүй. Зааврын 'Компьютер бэлдэх' хэсгийг харна уу.")


def run(cmd):
    """Командыг ажиллуулж, алдаа гарвал ойлгомжтой мессеж харуулна."""
    print("  $", " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode != 0:
        die(f"Команд амжилтгүй боллоо (код {r.returncode}).")


def probe(path: Path) -> dict:
    """Видеоны урт, хэмжээ, fps-ийг ffprobe-оор авна."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True)
    if out.returncode != 0:
        die(f"Видео уншиж чадсангүй: {path}")
    info = json.loads(out.stdout)
    st = info["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": round(float(num) / float(den), 3),
        "duration_s": round(float(info["format"]["duration"]), 2),
    }


def parse_time(t) -> float:
    """'01:23', '1:02:03', '83.5' гэх мэтийг секунд болгоно."""
    if t is None:
        return None
    parts = str(t).split(":")
    s = 0.0
    for p in parts:
        s = s * 60 + float(p)
    return s


def die(msg):
    print(f"\nАЛДАА: {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg):
    print(f"\n✔ {msg}")
