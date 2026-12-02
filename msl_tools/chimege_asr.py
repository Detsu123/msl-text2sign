import argparse, io, json, os, re, subprocess, tempfile, time, wave
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
import requests
from common import all_video_ids, data_root, die, interim_dir, ok, parse_video_id

API = "https://api.chimege.com/v1.2"
SR = 16000
MIN_S, MAX_S, CUT_FROM = 1.8, 20.0, 12.0   # 50KB min (wav) ~1.6s

def fmt(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def parse_srt_times(p):
    out = []
    for m in re.finditer(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", p.read_text(encoding="utf-8-sig")):
        g = [int(x) for x in m.groups()]
        out.append((g[0]*3600 + g[1]*60 + g[2] + g[3]/1000, g[4]*3600 + g[5]*60 + g[6] + g[7]/1000))
    return out

def speech_regions(wav, dur, noise, gap):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(wav), "-af", f"silencedetect=noise={noise}dB:d={gap}", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    regs, cur = [], 0.0
    for i, s in enumerate(st):
        if s - cur > 0.3: regs.append((cur, s))
        cur = en[i] if i < len(en) else dur
    if dur - cur > 0.3: regs.append((cur, dur))
    return regs

def split_long(regs, frames):
    """20с-ээс урт хэсгийг 12-20 сек-ийн хоорондох хамгийн нам гүм 0.1с цонхоор огтолно."""
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    win = SR // 10
    out = []
    for s, e in regs:
        while e - s > MAX_S:
            a, b = int((s + CUT_FROM) * SR), int((s + MAX_S) * SR)
            seg = pcm[a:b]
            n = len(seg) // win
            if n:
                rms = np.sqrt((seg[: n * win].reshape(n, win) ** 2).mean(axis=1))
                cut = (a + (int(rms.argmin()) + 0.5) * win) / SR
            else:
                cut = s + MAX_S
            out.append((s, cut)); s = cut
        out.append((s, e))
    return out

def chunk_bytes(frames, s, e, dur):
    if e - s < MIN_S:
        c = (s + e) / 2; s, e = max(0.0, c - MIN_S / 2), min(dur, c + MIN_S / 2)
    a, b = int(s * SR) * 2, int(e * SR) * 2
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(frames[a:b])
    return buf.getvalue()

def call(method, path, token, **kw):
    for attempt in range(6):
        try:
            r = requests.request(method, f"{API}/{path}", timeout=120, **kw)
        except requests.RequestException as ex:
            print(f"   network: {ex}"); time.sleep(3 * (attempt + 1)); continue
        if r.status_code == 200:
            return r
        code = r.headers.get("Error-Code", "")
        if r.status_code == 403:
            die(f"token error {code} (1000 invalid, 1001 missing, 1002 inactive, 1003 suspended)")
        if r.status_code == 400:
            print(f"   skip: audio error {code}"); return None
        print(f"   http {r.status_code}, retry"); time.sleep(3 * (attempt + 1))
    return None

def submit(data, token):
    r = call("POST", "stt-long", token, data=data, headers={"Content-Type": "application/octet-stream", "Token": token})
    return r.json().get("uuid") if r is not None else None

def fetch(uuid, token):
    """None = not ready yet; str = text."""
    r = call("GET", "stt-long-transcript", token, headers={"Token": token, "UUID": uuid})
    if r is None:
        return ""
    j = r.json()
    items = j if isinstance(j, list) else [j]
    if not items or not all(it.get("done") for it in items):
        return None
    return " ".join((it.get("transcription") or "").strip() for it in items).strip()

def transcribe_all(chunks, token, workers=6):
    done = [0]
    def sub(data):
        u = submit(data, token); done[0] += 1
        print(f"\r  sent {done[0]}/{len(chunks)}", end="", flush=True)
        return u
    with ThreadPoolExecutor(workers) as ex:
        uuids = list(ex.map(sub, chunks))
    print()
    texts = [None if u else "" for u in uuids]
    t0 = time.time()
    while any(t is None for t in texts):
        todo = [i for i, t in enumerate(texts) if t is None]
        with ThreadPoolExecutor(workers) as ex:
            for i, t in zip(todo, ex.map(lambda i: fetch(uuids[i], token), todo)):
                texts[i] = t
        left = sum(t is None for t in texts)
        print(f"\r  done {len(texts) - left}/{len(texts)}", end="", flush=True)
        if left:
            if time.time() - t0 > 1800:
                print("\n  timeout"); break
            time.sleep(2)
    print()
    return [t or "" for t in texts]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id", nargs="?"); ap.add_argument("--all", action="store_true"); ap.add_argument("--source")
    ap.add_argument("--src", choices=["audio", "vocals"], default="vocals", help="vocals.wav (default, demucs) or audio.wav")
    ap.add_argument("--times", help="take segment times from this srt (e.g. asr.srt from Gladia) instead of silence detection")
    ap.add_argument("--noise", type=float, default=-35, help="silence threshold dB")
    ap.add_argument("--gap", type=float, default=0.4, help="min silence length s")
    ap.add_argument("--workers", type=int, default=6, help="parallel requests")
    ap.add_argument("--token"); ap.add_argument("--force", action="store_true"); ap.add_argument("--root")
    a = ap.parse_args()
    token = a.token or os.environ.get("CHIMEGE_TOKEN")
    if not token:
        die("CHIMEGE_TOKEN missing")
    root = data_root(a.root)
    if a.all:
        ids = [v for v in all_video_ids(root) if not a.source or parse_video_id(v) == a.source]
    elif a.video_id:
        ids = [a.video_id]
    else:
        die("video_id or --all")
    for vid in ids:
        d = interim_dir(root, vid); src = d / f"{a.src}.wav"
        if not src.exists() and a.src == "vocals":
            src = d / "audio.wav"
        out = d / "asr.srt"
        if not src.exists():
            print(f"  ! {vid}: audio missing"); continue
        if out.exists() and not a.force and not a.times:
            print(f"  - {vid}: asr.srt exists (--force)"); continue
        print(f"\n-> {vid} ({src.name})")
        with tempfile.TemporaryDirectory() as tmp:
            w16 = Path(tmp) / "a16.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(w16)], check=True)
            with wave.open(str(w16)) as w:
                frames = w.readframes(w.getnframes()); dur = w.getnframes() / SR
            regs = parse_srt_times(Path(a.times)) if a.times else speech_regions(w16, dur, a.noise, a.gap)
        regs = split_long(regs, frames)
        print(f"  {len(regs)} segments, {dur / 60:.1f} min")
        texts = transcribe_all([chunk_bytes(frames, s, e, dur) for s, e in regs], token, a.workers)
        rows, lines = [], []
        for (s, e), text in zip(regs, texts):
            rows.append({"start": round(s, 3), "end": round(e, 3), "text": text})
            print(f"  [{fmt(s)}] {text}")
            if text:
                lines += [str(len(lines) // 4 + 1), f"{fmt(s)} --> {fmt(e)}", text, ""]
        (d / "chimege.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.times and Path(a.times).resolve() == out.resolve():
            Path(a.times).replace(d / "asr_times_backup.srt")
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"  {len(lines) // 4} lines -> {out}")
    ok("Chimege done.")

if __name__ == "__main__":
    main()
