"""АЛХАМ 1. .pose файлуудаас 110 цэг сонгож, нормчилж, сургалтын өгөгдөл бэлтгэх.

  python prepare.py --config configs/default.yaml

Оролт (configs/default.yaml):
  data_root   export.py --out хавтас (03_processed/segments.jsonl, splits/v1/)
  raw_roots   5 гишүүний msl-data хавтас (01_interim/.../pose/full.pose). Заавал биш:
              өгвөл VQ-VAE бүтэн нэвтрүүлэг дээр сурч, шалгаагүй өгүүлбэрийн цонхыг хойш шилжүүлнэ.
  mnsl_root   msl-data/mnsl хавтас (segments.jsonl, pose/). Заавал биш.
  verified_list  хүн шалгасан video_id-ийн жагсаалт (мөр бүрт нэг). Өгвөл dev/test-ийг зөвхөн
              эднээс, хамгийн сүүлийн огноотойгоор нь сонгоно (өгүүллийн IX бүлэг).
Үр дүн (work_dir):
  segments/ full/ mnsl/   data.bin, mask.bin, index.jsonl
  stats.npz splits.json signers.json reference.pose prepare_report.md
"""
import collections
import json
import re
from pathlib import Path

import numpy as np

from data.keypoints import select_points
from data.normalize_text import normalize
from data.process import process_sequence
from data.store import StoreWriter
from utils import base_parser, load_config, read_jsonl, work_dir

VID_RE = re.compile(r"^(?P<source>[a-z_]+)_(?P<date>\d{8})_(?P<num>\d{3})$")


def read_pose(path):
    from pose_format import Pose
    with open(path, "rb") as f:
        return Pose.read(f.read())


def find_full(raw_roots, vid):
    m = VID_RE.match(vid)
    if not m:
        return None
    for r in raw_roots:
        p = Path(r) / "01_interim" / m.group("source") / vid / "pose" / "full.pose"
        if p.exists():
            return p
    return None


def make_splits(rows, cfg, data_root, log):
    """segment_id -> split. verified_list өгвөл өгүүллийн дүрмээр, эс бөгөөс splits/<ver>/ ашиглана."""
    vids = sorted({r["video_id"] for r in rows})
    vl = cfg.get("verified_list")
    fs = cfg.get("fixed_splits")
    if fs:                                   # keep old dev/test exactly, every new video -> train
        old = json.loads(Path(fs).read_text(encoding="utf-8"))["video_split"]
        verified = {l.strip() for l in Path(vl).read_text(encoding="utf-8").splitlines() if l.strip()} if vl else None
        vsplit = {v: old.get(v, "train") for v in vids}
        lost = sorted(v for v, s in old.items() if s != "train" and v not in vids)
        if lost:
            raise SystemExit(f"fixed_splits: old dev/test videos missing from the new data: {lost}")
        new = [v for v in vids if v not in old]
        log(f"fixed_splits: {len(old)} old videos keep their split, {len(new)} new videos -> train")
        return {r["segment_id"]: vsplit[r["video_id"]] for r in rows}, verified
    if vl:
        verified = {l.strip() for l in Path(vl).read_text(encoding="utf-8").splitlines() if l.strip()}
        ver = [v for v in vids if v in verified]
        missing = verified - set(vids)
        if missing:
            log(f"⚠ verified_list-ийн {len(missing)} video_id segments.jsonl-д алга: {sorted(missing)[:5]}")
        ver.sort(key=lambda v: (VID_RE.match(v).group("date") if VID_RE.match(v) else v, v))
        nt, nd = cfg.get("n_test_videos", 3), cfg.get("n_dev_videos", 3)
        test, dev = set(ver[-nt:]) if nt else set(), set(ver[-(nt + nd):-nt] if nt else ver[-nd:])
        vsplit = {v: ("test" if v in test else "dev" if v in dev else "train") for v in vids}
        seg = {r["segment_id"]: vsplit[r["video_id"]] for r in rows}
        return seg, verified
    sdir = Path(data_root) / "splits" / cfg.get("split_version", "v1")
    seg = {}
    for name in ("train", "dev", "test"):
        p = sdir / f"{name}.txt"
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    seg[l.strip()] = name
    if not seg:
        raise SystemExit(f"{sdir} дотор train/dev/test.txt алга. make_splits.py ажиллуулах эсвэл verified_list өгнө үү.")
    return seg, None


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = work_dir(cfg)
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    data_root = Path(cfg["data_root"]).expanduser()
    seg_file = data_root / "03_processed" / "segments.jsonl"
    if not seg_file.exists():
        raise SystemExit(f"{seg_file} алга. data_root-ийг export.py --out хавтас руу заана уу.")
    rows = read_jsonl(seg_file)
    n_all = len(rows)
    if not cfg.get("include_unusable", False):
        rows = [r for r in rows if r.get("usable", True)]
    log(f"segments.jsonl: {n_all} өгүүлбэр, ашиглах {len(rows)}")

    split_of, verified = make_splits(rows, cfg, data_root, log)
    rows = [r for r in rows if r["segment_id"] in split_of]
    raw_roots = [Path(r).expanduser() for r in (cfg.get("raw_roots") or [])]
    fps = cfg.get("fps", 25)
    shift_s, shift_e = cfg.get("lag_shift", [0.5, 1.5])
    smooth = cfg.get("smooth_input", True)

    signers = sorted({r.get("signer_id") or "" for r in rows})
    signer_ids = {s: i for i, s in enumerate(["<unk>"] + [s for s in signers if s])}
    (out / "signers.json").write_text(json.dumps(signer_ids, ensure_ascii=False, indent=1), encoding="utf-8")

    by_video = collections.defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    video_split = {}
    for v, rs in by_video.items():
        video_split[v] = collections.Counter(split_of[r["segment_id"]] for r in rs).most_common(1)[0][0]

    acc = np.zeros(330, np.float64), np.zeros(330, np.float64), np.zeros(330, np.float64)  # n, sum, sumsq

    def accumulate(xyz, mask):
        m = np.repeat(mask, 3, axis=1)
        x = xyz.reshape(len(xyz), -1).astype(np.float64)
        acc[0][:] += m.sum(0)
        acc[1][:] += (x * m).sum(0)
        acc[2][:] += (x * x * m).sum(0)

    ref_saved = False
    segw = StoreWriter(out / "segments")
    fullw = StoreWriter(out / "full")
    n_full, n_shifted, n_from_seg = 0, 0, 0
    for vi, (vid, rs) in enumerate(sorted(by_video.items()), 1):
        full_path = find_full(raw_roots, vid) if raw_roots else None
        is_verified = verified is None or vid in verified
        vsplit = video_split[vid]
        print(f"[{vi}/{len(by_video)}] {vid} ({vsplit}, {'шалгасан' if is_verified else 'шалгаагүй'}, "
              f"{'full.pose' if full_path else 'өгүүлбэрийн pose'}) {len(rs)} өгүүлбэр", flush=True)
        full_xyz = full_conf = None
        if full_path:
            pose = read_pose(full_path)
            full_xyz, full_conf = select_points(pose)
            if not ref_saved:
                save_reference(pose, out / "reference.pose")
                ref_saved = True
            del pose
            if vsplit == "train":
                xyz, mask, scale = process_sequence(full_xyz, full_conf, fps, smooth)
                fullw.add(xyz, mask, id=vid, video_id=vid, split=vsplit)
                accumulate(xyz, mask)
                n_full += 1
        for r in rs:
            if full_xyz is not None:
                s_ms, e_ms = r["start_ms"], r["end_ms"]
                if not is_verified:
                    s_ms, e_ms = s_ms + shift_s * 1000, e_ms + shift_e * 1000
                    n_shifted += 1
                a, b = int(s_ms / 1000 * fps), int(e_ms / 1000 * fps) + 1
                xyz, conf = full_xyz[a:b], full_conf[a:b]
            else:
                p = data_root / "03_processed" / r["pose_file"]
                if not p.exists():
                    log(f"⚠ {p} алга, алгаслаа")
                    continue
                pose = read_pose(p)
                xyz, conf = select_points(pose)
                if not ref_saved:
                    save_reference(pose, out / "reference.pose")
                    ref_saved = True
                n_from_seg += 1
            if len(xyz) < 4:
                continue
            xyz, mask, scale = process_sequence(xyz, conf, fps, smooth)
            split = split_of[r["segment_id"]]
            segw.add(xyz, mask, id=r["segment_id"], video_id=vid, split=split, text=r["text_mn"],
                     text_norm=normalize(r["text_mn"]), signer=signer_ids.get(r.get("signer_id") or "", 0),
                     source=r.get("source", ""), verified=bool(is_verified), duration_s=r.get("duration_s"))
            if split == "train" and full_xyz is None:
                accumulate(xyz, mask)
    n_seg, f_seg = segw.close()
    n_fv, f_full = fullw.close()
    log(f"Өгүүлбэр: {n_seg} ({f_seg} кадр). Бүтэн нэвтрүүлэг (VQ-VAE): {n_fv} ({f_full} кадр)")
    if raw_roots and n_full == 0:
        log("⚠ raw_roots өгсөн ч full.pose олдсонгүй. Зам зөв эсэхийг шалгана уу (…/01_interim/<эх>/<video_id>/pose/full.pose)")
    if n_shifted:
        log(f"Шалгаагүй {n_shifted} өгүүлбэрийн цонхыг +{shift_s}/+{shift_e} сек шилжүүлсэн")
    elif verified is not None and n_from_seg:
        log("⚠ Шалгаагүй өгүүлбэрийн цонхыг шилжүүлж чадсангүй (full.pose хэрэгтэй, raw_roots өгнө үү)")

    # --- mnsl.mn толь ---
    mnsl_root = cfg.get("mnsl_root")
    n_m = 0
    if mnsl_root and (Path(mnsl_root) / "segments.jsonl").exists():
        mw = StoreWriter(out / "mnsl")
        mrows = [r for r in read_jsonl(Path(mnsl_root) / "segments.jsonl") if r.get("usable", True) and r.get("text_mn")]
        for i, r in enumerate(mrows, 1):
            p = Path(mnsl_root) / r["pose_file"]
            if not p.exists():
                continue
            pose = read_pose(p)
            xyz, conf = select_points(pose)
            a, b = int(r["start_ms"] / 1000 * fps), int(r["end_ms"] / 1000 * fps) + 1
            xyz, conf = xyz[a:b], conf[a:b]
            if len(xyz) < 4:
                continue
            xyz, mask, _ = process_sequence(xyz, conf, fps, smooth)
            mw.add(xyz, mask, id=r["segment_id"], video_id=r.get("video_id", ""), split="train", text=r["text_mn"],
                   text_norm=normalize(r["text_mn"]), signer=0, source="mnsl_dict", kind=r.get("kind", ""))
            accumulate(xyz, mask)
            if i % 200 == 0:
                print(f"  mnsl {i}/{len(mrows)}", flush=True)
        n_m, f_m = mw.close()
        log(f"mnsl.mn толь: {n_m} клип ({f_m} кадр)")
    else:
        log("mnsl.mn толь өгөөгүй (mnsl_root): толь бичгийн шатыг алгасна")

    n, s, ss = acc
    n = np.maximum(n, 1)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0))
    std = np.where(std < 1e-3, 1.0, std)  # хүзүү зэрэг тогтмол цэг
    np.savez(out / "stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))

    counts = collections.Counter(split_of[r["segment_id"]] for r in rows)
    vcounts = collections.Counter(video_split.values())
    splits = {"segments": counts, "videos": vcounts, "video_split": video_split,
              "verified_list": bool(verified)}
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")
    log("Хуваалт: " + ", ".join(f"{k} {vcounts[k]} видео / {counts[k]} өгүүлбэр" for k in ("train", "dev", "test")))
    log(f"Хэлмэрч: {len(signer_ids) - 1}")
    (out / "prepare_report.md").write_text("\n".join("- " + l for l in report) + "\n", encoding="utf-8")
    print(f"\n✔ Бэлэн: {out}")


def save_reference(pose, path):
    """generate.py-д ашиглах толгой мэдээлэлтэй 1 кадрын pose."""
    from pose_format import Pose
    from pose_format.numpy import NumPyPoseBody
    body = NumPyPoseBody(fps=pose.body.fps, data=np.asarray(pose.body.data[:1]), confidence=np.asarray(pose.body.confidence[:1]))
    with open(path, "wb") as f:
        Pose(pose.header, body).write(f)


if __name__ == "__main__":
    main()
# [run2 patch]
