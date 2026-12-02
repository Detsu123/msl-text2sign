"""АЛХАМ 4а (Gladia). Дуунаас монгол текст гаргаж asr.srt үүсгэнэ (Whisper-ийн оронд).

Gladia (solaria-1) монгол хэлийг дэмждэг. Шинэ бүртгэлд үнэгүй кредит өгдөг.
API түлхүүрээ https://app.gladia.io дээрээс аваад:
  PowerShell:  $env:GLADIA_API_KEY = "xxxxxxxx"
  bash:        export GLADIA_API_KEY=xxxxxxxx

  python gladia_asr.py munkh_tunkh_20201025_001
  python gladia_asr.py munkh_tunkh_20201025_001 --src vocals   # demucs-ийн vocals.wav-ийг илгээх
  python gladia_asr.py --all --source munkh_tunkh              # энэ эх сурвалжийн asr.srt-гүй бүгдийг

Үр дүн (01_interim/.../): asr.srt (crop.mp4-ийн цагтай), gladia.json (бүтэн хариу).
Дараа нь: python make_eaf.py <VID>   (eaf байгаа бол --force, АНХААР засвар устана)
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from common import all_video_ids, data_root, die, interim_dir, ok, parse_video_id

API = "https://api.gladia.io/v2"


def fmt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_flac(wav: Path, tmp: Path) -> Path:
    """Илгээх файлыг багасгана: 16 кГц моно FLAC (12 мин ≈ 10 МБ)."""
    out = tmp / "upload.flac"
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "16000", str(out)])
    if r.returncode != 0 or not out.exists():
        die(f"ffmpeg хөрвүүлж чадсангүй: {wav}")
    return out


def transcribe(path: Path, key: str, prompt_words):
    h = {"x-gladia-key": key}
    print(f"  Илгээж байна: {path.name} ({path.stat().st_size / 1e6:.1f} МБ)")
    with open(path, "rb") as f:
        r = requests.post(f"{API}/upload", headers=h, files={"audio": (path.name, f, "audio/flac")}, timeout=600)
    if r.status_code >= 300:
        die(f"upload алдаа {r.status_code}: {r.text[:500]}")
    audio_url = r.json()["audio_url"]

    body = {
        "audio_url": audio_url,
        "model": "solaria-1",
        "language_config": {"languages": ["mn"], "code_switching": False},
        "subtitles": True,
        "subtitles_config": {"formats": ["srt"]},
    }
    if prompt_words:
        body["custom_vocabulary"] = True
        body["custom_vocabulary_config"] = {"vocabulary": prompt_words}
    r = requests.post(f"{API}/pre-recorded", headers=h, json=body, timeout=60)
    if r.status_code >= 300 and prompt_words:
        print(f"  ⚠ custom_vocabulary-г хүлээж авсангүй ({r.status_code}), түүнгүйгээр дахин оролдож байна")
        body.pop("custom_vocabulary"); body.pop("custom_vocabulary_config")
        r = requests.post(f"{API}/pre-recorded", headers=h, json=body, timeout=60)
    if r.status_code >= 300:
        die(f"pre-recorded алдаа {r.status_code}: {r.text[:500]}")
    job = r.json()["id"]
    print(f"  Ажил: {job}. Хүлээж байна...", end="", flush=True)

    t0 = time.time()
    while True:
        time.sleep(5)
        r = requests.get(f"{API}/pre-recorded/{job}", headers=h, timeout=60)
        if r.status_code >= 300:
            die(f"\nстатус алдаа {r.status_code}: {r.text[:500]}")
        data = r.json()
        st = data.get("status")
        if st == "done":
            print(f" дууслаа ({time.time() - t0:.0f} сек)")
            return data
        if st == "error":
            die(f"\nGladia алдаа: {json.dumps(data, ensure_ascii=False)[:800]}")
        print(".", end="", flush=True)


def to_srt(data) -> str:
    tr = (data.get("result") or {}).get("transcription") or {}
    utts = tr.get("utterances") or []
    if utts:
        lines, i = [], 0
        for u in utts:
            text = (u.get("text") or "").strip()
            if not text:
                continue
            i += 1
            lines += [str(i), f"{fmt(u['start'])} --> {fmt(u['end'])}", text, ""]
        return "\n".join(lines)
    for s in tr.get("subtitles") or []:
        if s.get("format") == "srt":
            return s["subtitles"]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", help="--all үед зөвхөн энэ эх сурвалж (жишээ munkh_tunkh)")
    ap.add_argument("--src", choices=["audio", "vocals"], default="audio",
                    help="audio.wav (default) эсвэл demucs-ийн vocals.wav-ийг илгээх")
    ap.add_argument("--words", default="Мөнх, Тунх", help="дүрийн нэр г.м. таслалаар (custom vocabulary)")
    ap.add_argument("--key", help="API түлхүүр (default: GLADIA_API_KEY орчны хувьсагч)")
    ap.add_argument("--force", action="store_true", help="байгаа asr.srt-г дарж бичих")
    ap.add_argument("--root")
    args = ap.parse_args()

    key = args.key or os.environ.get("GLADIA_API_KEY")
    if not key:
        die("API түлхүүр алга. app.gladia.io-оос аваад GLADIA_API_KEY-д өгнө үү.")
    root = data_root(args.root)
    if args.all:
        ids = [v for v in all_video_ids(root) if not args.source or parse_video_id(v) == args.source]
    elif args.video_id:
        ids = [args.video_id]
    else:
        die("video_id эсвэл --all өгнө үү.")
    words = [w.strip() for w in args.words.split(",") if w.strip()]

    for vid in ids:
        d = interim_dir(root, vid)
        wav, out = d / f"{args.src}.wav", d / "asr.srt"
        if not wav.exists():
            print(f"  ⚠ {vid}: {wav.name} алга ({'crop.py' if args.src == 'audio' else 'asr.py --vocals'})")
            continue
        if out.exists() and not args.force:
            print(f"  • {vid}: asr.srt байна, алгаслаа (--force)")
            continue
        print(f"\n→ {vid}")
        with tempfile.TemporaryDirectory() as tmp:
            data = transcribe(to_flac(wav, Path(tmp)), key, words)
        (d / "gladia.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        srt = to_srt(data)
        if not srt.strip():
            print(f"  ⚠ {vid}: текст хоосон ирлээ, gladia.json-г шалгана уу")
            continue
        out.write_text(srt, encoding="utf-8")
        n = srt.count(" --> ")
        print(f"  {n} өгүүлбэр -> {out}")
        for block in srt.strip().split("\n\n")[:8]:
            print("   ", block.split("\n", 2)[-1].replace("\n", " "))
    ok("Gladia ASR дууслаа.")


if __name__ == "__main__":
    main()
