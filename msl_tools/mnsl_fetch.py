"""mnsl.mn толь бичгээс (1398 дохио) үг, жишээ өгүүлбэрийн видеог татаж pose гаргана.

АНХААР: видеог татахаас өмнө Тэгш Тусгал ТББ-ээс зөвшөөрөл авсан байх ёстой.

  python msl_tools/mnsl_fetch.py list              # 1. жагсаалт + текст (видеогүй, ~20 мин)
  python msl_tools/mnsl_fetch.py list --limit 5    #    туршилт: эхний 5 үг
  python msl_tools/mnsl_fetch.py download          # 2. видео татах (зөвшөөрлийн дараа)
  python msl_tools/mnsl_fetch.py pose --workers 4  # 3. pose гаргах + segments.jsonl
  python msl_tools/mnsl_fetch.py segments          #    зөвхөн segments.jsonl-г дахин үүсгэх (pose гаргахгүй)
  python msl_tools/mnsl_fetch.py repose            # 4. usable=false клипүүдийг нарийн тохиргоогоор дахин гаргах

Клип бүрийн эхэн, төгсгөлд гар доош буусан (гар илрээгүй) кадрууд байдаг.
segments.jsonl-д тэдгээрийг тооцохгүй: start_ms/end_ms нь гар анх гарсан ба
сүүлд харагдсан кадрын хооронд (±--pad кадр). pose файл өөрөө өөрчлөгдөхгүй.

Хэдэн ч удаа дахин ажиллуулж болно: байгаа файлуудыг алгасна.
Үр дүн (msl-data/mnsl/):
  entries.jsonl    нэг мөр = нэг үг (текст, монгол бичиг, gloss, ангилал, видеоны хаяг)
  videos/          0002_sign.mp4, 0002_ex1.mp4 ...
  pose/            mnsl_0002_sign.pose ...
  segments.jsonl   сургалтын мөрүүд (03_processed/segments.jsonl-тэй ижил талбарууд)
"""
import argparse
import html
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from common import CROP_HEIGHT, FPS, data_root, die, ok, require_ffmpeg

BASE = "https://mnsl.mn/ug/"
HEADERS = {"User-Agent": "MSL-research-dataset/1.0 (+contact via project lead)"}
TAX = {"order-1": "hands", "order-2": "handshape", "order-3": "location", "order-4": "other"}


def get(session, url, tries=4):
    for i in range(tries):
        try:
            r = session.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  ⚠ {e} — {2 ** i} сек хүлээгээд дахин оролдоно")
            time.sleep(2 ** i)


def attrs(tag):
    return dict(re.findall(r'([\w-]+)="([^"]*)"', tag))


def clean(t):
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def parse_entry(page, url):
    """Үгийн хуудаснаас текст, видео, ангиллыг гаргана."""
    h1 = [clean(t) for t in re.findall(r"<h1[^>]*>(.*?)</h1>", page, re.S)]
    m = re.search(r'class="ms1[^"]*">(.*?)</div>', page, re.S)
    sign = re.search(r'wp-block-video"><video[^>]*?\ssrc="([^"]+)"', page)
    if not sign or len(h1) < 2:
        return None
    sign_url = html.unescape(sign.group(1))
    num = int(re.sub(r"\D", "", h1[0]) or 0)
    stem = Path(sign_url).stem                      # 0002_ХОЛ -> gloss ХОЛ
    gloss = stem.split("_", 1)[1] if "_" in stem else ""
    texts = {n: clean(t) for n, t in re.findall(r'data-bs-target="#modal_(\d+)"[^>]*>([^<]+)</a>', page)}
    examples = []
    for tag in re.findall(r"<video\b[^>]*>", page):
        a = attrs(tag)
        vid = a.get("id", "")
        if vid.startswith("video_thumb_") and a.get("data-src"):
            n = vid[len("video_thumb_"):]
            examples.append({"url": html.unescape(a["data-src"]), "text_mn": texts.get(n, "")})
    tax = {v: [] for v in TAX.values()}
    block = page[page.find("ugtaxo mob-no"):] if "ugtaxo mob-no" in page else ""
    for order, imgs in re.findall(r'class="col (order-\d)[^"]*">(.*?)</div>', block[:3000], re.S):
        for src in re.findall(r'src="([^"]+)"', imgs):
            tax[TAX.get(order, "other")].append(Path(html.unescape(src)).stem)
    topic = [clean(t) for t in re.findall(r'href="https://mnsl\.mn/sedev/[^"]*">([^<]+)</a>', page)]
    return {
        "num": num,
        "headword": h1[1],
        "lemmas": [w.strip() for w in h1[1].split(",") if w.strip()],
        "mongol_script": clean(m.group(1)) if m else "",
        "gloss": gloss,
        "sign_url": sign_url,
        "examples": examples,
        "taxonomy": tax,
        "topic": topic,
        "page_url": url,
    }


def cmd_list(root, args):
    import requests
    out = root / "mnsl" / "entries.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["page_url"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    s = requests.Session()
    urls, page = [], 1
    while True:
        r = get(s, f"{BASE}?sf_paged={page}")
        found = list(dict.fromkeys(re.findall(r'href="(https://mnsl\.mn/ug/\d+-[^"]+)"', r.text)))
        new = [u for u in found if u not in urls]
        if not new:  # сүүлийн хуудсаас цааш хоосон эсвэл давтагдана
            break
        urls += new
        print(f"  жагсаалтын {page}-р хуудас: нийт {len(urls)} үг")
        if args.limit and len(urls) >= args.limit:
            urls = urls[:args.limit]
            break
        page += 1
        time.sleep(args.delay)
    todo = [u for u in urls if u not in done]
    print(f"{len(urls)} үг, үүнээс {len(todo)} нь шинэ")
    bad = 0
    with open(out, "a", encoding="utf-8") as f:
        for i, u in enumerate(todo, 1):
            e = parse_entry(get(s, u).text, u)
            if e is None:
                bad += 1
                print(f"  ⚠ уншиж чадсангүй: {u}")
            else:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  [{i}/{len(todo)}] {e['num']}. {e['headword']}  ({len(e['examples'])} жишээ)")
            time.sleep(args.delay)
    ok(f"{out}  ({len(done) + len(todo) - bad} үг{f', {bad} алдаатай' if bad else ''})")


def entries(root):
    p = root / "mnsl" / "entries.jsonl"
    if not p.exists():
        die("entries.jsonl алга. Эхлээд: python msl_tools/mnsl_fetch.py list")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def clips(root):
    """(segment_id, видеоны хаяг, локал файл, төрөл, текст, entry) жагсаалт."""
    vdir = root / "mnsl" / "videos"
    for e in entries(root):
        n = f"{e['num']:04d}"
        yield f"mnsl_{n}_sign", e["sign_url"], vdir / f"{n}_sign.mp4", "sign", e["headword"], e
        for k, ex in enumerate(e["examples"], 1):
            yield f"mnsl_{n}_ex{k}", ex["url"], vdir / f"{n}_ex{k}.mp4", "sentence", ex["text_mn"], e


def cmd_download(root, args):
    import requests
    print("АНХААР: Тэгш Тусгал ТББ-ийн зөвшөөрөлтэй гэж үзэж байна.")
    s = requests.Session()
    todo = [c for c in clips(root) if not c[2].exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} видео татна")
    for i, (seg, url, path, *_) in enumerate(todo, 1):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        r = get(s, url)
        tmp.write_bytes(r.content)
        tmp.replace(path)
        print(f"  [{i}/{len(todo)}] {path.name}  ({len(r.content) // 1024} KB)")
        time.sleep(args.delay)
    ok(f"Видео: {root / 'mnsl' / 'videos'}")


def pose_one(video, out, config=None, height=CROP_HEIGHT):
    """Мэдээний дататай ижил болгоно (25 fps, өндөр 512), дараа нь pose гаргана.
    height=None бол анхны хэмжээгээр (repose-д: жижиг гарыг илүү сайн таньдаг)."""
    from pose_format.bin.pose_estimation import pose_video
    vf = f"scale=-2:{height},fps={FPS}" if height else f"fps={FPS}"
    with tempfile.TemporaryDirectory() as td:
        norm = Path(td) / "norm.mp4"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
                            "-vf", vf, "-an", str(norm)])
        if r.returncode != 0:
            return f"ffmpeg алдаа: {video.name}"
        tmp = out.with_suffix(".tmp")
        pose_video(str(norm), str(tmp), "mediapipe",
                   additional_config=dict(config or {"model_complexity": 1}), progress=False)
        tmp.replace(out)
    return None


# repose-д туршиж үзэх тохиргоонууд: илүү том модел, бага босго, анхны нягтрал
REPOSE_CONFIGS = {
    "c2": {"model_complexity": 2, "min_detection_confidence": 0.3, "min_tracking_confidence": 0.3},
    "c2_static": {"model_complexity": 2, "min_detection_confidence": 0.3, "static_image_mode": True},
}


def hand_window(pose, pad):
    """Гар илэрсэн эхний ба сүүлийн кадр (pad-аар тэлсэн). Гар огт байхгүй бол None."""
    import numpy as np
    conf = pose.body.confidence[:, 0, :]
    names = [c.name for c in pose.header.components]
    sizes = [len(c.points) for c in pose.header.components]
    starts = np.cumsum([0] + sizes)
    hand = np.zeros(len(conf), bool)
    for n, a, b in zip(names, starts, starts[1:]):
        if n in ("LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"):
            hand |= (conf[:, a:b] > 0).any(1)
    idx = np.flatnonzero(hand)
    if len(idx) == 0:
        return None
    return max(0, idx[0] - pad), min(len(conf), idx[-1] + 1 + pad)


def trimmed_ratio(pose, pad):
    """Гар буусан эхлэл/төгсгөлийг хасаад (a, b, гарын хувь, нүүрний хувь)."""
    from export import hands_ratio
    n = len(pose.body.data)
    win = hand_window(pose, pad)
    a, b = win if win else (0, n)
    cut = SimpleNamespace(header=pose.header, body=SimpleNamespace(confidence=pose.body.confidence[a:b]))
    hands, face = hands_ratio(cut)
    return a, b, hands, face, win is None


def read_pose(path):
    from pose_format import Pose
    with open(path, "rb") as f:
        return Pose.read(f.read())


def repose_one(video, seg, pdir, pad):
    """Хэд хэдэн тохиргоогоор дахин гаргаад хамгийн олон гар илэрсэнийг буцаана."""
    best = None
    for name, cfg in REPOSE_CONFIGS.items():
        out = pdir / "_repose" / f"{seg}.{name}.pose"
        if not out.exists():
            err = pose_one(video, out, cfg, height=None)
            if err:
                continue
        hands = trimmed_ratio(read_pose(out), pad)[2]
        if best is None or hands > best[1]:
            best = (out, hands, name)
    return best


def cmd_repose(root, args):
    """usable=false болсон клипүүдэд pose-г илүү нарийн тохиргоогоор дахин гаргана."""
    require_ffmpeg()
    pdir = root / "mnsl" / "pose"
    seg_file = root / "mnsl" / "segments.jsonl"
    if not seg_file.exists():
        die("segments.jsonl алга. Эхлээд: python msl_tools/mnsl_fetch.py pose")
    rows = [json.loads(l) for l in seg_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = {r["segment_id"]: r["hands_visible"] for r in rows if not r["usable"] and r["text_mn"]}
    todo = [c for c in clips(root) if c[0] in bad and c[2].exists()]
    print(f"{len(todo)} клипэнд pose-г дахин гаргана (тохиргоо бүрээр, нэг клип ~10-30 сек)")
    (pdir / "_repose").mkdir(parents=True, exist_ok=True)
    (pdir / "_old").mkdir(parents=True, exist_ok=True)
    better = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(repose_one, c[2], c[0], pdir, args.pad): c[0] for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            seg, best = futs[f], f.result()
            old = bad[seg]
            if best and best[1] > old:
                cur = pdir / f"{seg}.pose"
                backup = pdir / "_old" / f"{seg}.pose"
                if not backup.exists():
                    cur.replace(backup)
                best[0].replace(cur)
                better += 1
                print(f"  [{i}/{len(todo)}] {seg}: гар {old:.0%} -> {best[1]:.0%} ({best[2]})")
            else:
                print(f"  [{i}/{len(todo)}] {seg}: гар {old:.0%}, сайжирсангүй")
    print(f"{better}/{len(todo)} клип сайжирлаа (хуучин pose: {pdir / '_old'})")
    cmd_segments(root, args)


def cmd_pose(root, args):
    require_ffmpeg()
    pdir = root / "mnsl" / "pose"
    pdir.mkdir(parents=True, exist_ok=True)
    all_clips = list(clips(root))
    todo = [c for c in all_clips if c[2].exists() and not (pdir / f"{c[0]}.pose").exists()]
    print(f"{len(todo)} клипэнд pose гаргана ({args.workers} зэрэг)")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(pose_one, c[2], pdir / f"{c[0]}.pose"): c[0] for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            err = f.result()
            print(f"  [{i}/{len(todo)}] {futs[f]}" + (f"  ⚠ {err}" if err else ""))
    cmd_segments(root, args)


def cmd_segments(root, args):
    pdir = root / "mnsl" / "pose"
    rows, no_hands = [], 0
    for seg, url, path, kind, text, e in clips(root):
        p = pdir / f"{seg}.pose"
        if not p.exists():
            continue
        pose = read_pose(p)
        n = len(pose.body.data)
        a, b, hands, face, none = trimmed_ratio(pose, args.pad)
        no_hands += none
        dur = (b - a) / FPS
        rows.append({
            "segment_id": seg, "video_id": f"mnsl_{e['num']:04d}", "source": "mnsl_dict",
            "signer_id": "", "start_ms": round(a / FPS * 1000), "end_ms": round(b / FPS * 1000),
            "duration_s": round(dur, 2), "fps": FPS, "clip_frames": n,
            "kind": kind, "text_mn": text, "lemmas": e["lemmas"] if kind == "sign" else [],
            "gloss": e["gloss"] if kind == "sign" else "",
            "mongol_script": e["mongol_script"] if kind == "sign" else "",
            "taxonomy": e["taxonomy"] if kind == "sign" else {}, "topic": e["topic"],
            "hands_visible": hands, "face_visible": face, "usable": hands >= args.min_hands and dur >= 0.3 and bool(text),
            "pose_file": f"pose/{seg}.pose", "url": url,
        })
    out = root / "mnsl" / "segments.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    n_sign = sum(r["kind"] == "sign" for r in rows)
    for k in ("sign", "sentence"):
        h = [r["hands_visible"] for r in rows if r["kind"] == k]
        if h:
            bins = [sum(lo <= v < hi for v in h) for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01))]
            print(f"  {k}: гар <50%: {bins[0]}, 50-70%: {bins[1]}, 70-90%: {bins[2]}, 90%+: {bins[3]}")
    ok(f"{out}: {len(rows)} мөр ({n_sign} дохио, {len(rows) - n_sign} өгүүлбэр), "
       f"ашиглах боломжтой {sum(r['usable'] for r in rows)}"
       + (f", гар огт илрээгүй {no_hands}" if no_hands else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["list", "download", "pose", "segments", "repose"])
    ap.add_argument("--limit", type=int, help="туршилтад: зөвхөн эхний N")
    ap.add_argument("--delay", type=float, default=0.5, help="хүсэлт хоорондын завсар, сек (сайтад ачаалал өгөхгүй)")
    ap.add_argument("--workers", type=int, default=2, help="pose зэрэг гаргах тоо")
    ap.add_argument("--min-hands", type=float, default=0.7, help="тайрсан хэсэгт гар илэрсэн кадрын доод хувь")
    ap.add_argument("--pad", type=int, default=3, help="гарын өмнө/дараа үлдээх кадр")
    ap.add_argument("--root")
    args = ap.parse_args()
    root = data_root(args.root)
    {"list": cmd_list, "download": cmd_download, "pose": cmd_pose, "segments": cmd_segments, "repose": cmd_repose}[args.step](root, args)


if __name__ == "__main__":
    main()
