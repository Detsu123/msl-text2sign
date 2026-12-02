"""АЛХАМ 6б. train/dev/test хуваах ба хуралд зориулсан статистик гаргах.

  python make_splits.py
  python make_splits.py --version v1 --seed 42

Нэг видеоны бүх өгүүлбэр нэг л хэсэгт орно (test-д "хууран" орохгүй).
Үр дүн: splits/<version>/{train,dev,test}.txt  ба  03_processed/stats.md
"""
import argparse
import collections
import json
import random

from common import data_root, die, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--include-unusable", action="store_true")
    ap.add_argument("--root")
    args = ap.parse_args()

    root = data_root(args.root)
    seg_file = root / "03_processed" / "segments.jsonl"
    if not seg_file.exists():
        die("segments.jsonl алга. Эхлээд export.py ажиллуулна уу.")
    rows = [json.loads(l) for l in seg_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not args.include_unusable:
        rows = [r for r in rows if r["usable"]]
    if not rows:
        die("Ашиглах боломжтой өгүүлбэр алга.")

    by_video = collections.defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    videos = sorted(by_video)
    random.Random(args.seed).shuffle(videos)

    total = len(rows)
    split = {"test": [], "dev": [], "train": []}
    counts = {"test": 0, "dev": 0}
    for v in videos:
        n = len(by_video[v])
        if len(videos) >= 3 and counts["test"] < args.test * total:
            name = "test"
        elif len(videos) >= 3 and counts["dev"] < args.dev * total:
            name = "dev"
        else:
            name = "train"
        split[name].append(v)
        counts[name] = counts.get(name, 0) + n
    if len(videos) < 3:
        print("⚠ 3-аас цөөн видео байгаа тул бүгд train-д орлоо.")

    out = root / "splits" / args.version
    out.mkdir(parents=True, exist_ok=True)
    for name, vids in split.items():
        ids = [r["segment_id"] for v in vids for r in by_video[v]]
        (out / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"  {name}: {len(vids)} видео, {len(ids)} өгүүлбэр")

    # --- статистик ---
    def hours(rs):
        return sum(r["duration_s"] for r in rs) / 3600
    vocab = collections.Counter(g for r in rows for g in r["gloss"].split())
    lines = ["# Датасэтийн статистик", "",
             "| Эх сурвалж | Видео | Өгүүлбэр | Цаг | Gloss-той өгүүлбэр |", "| --- | --- | --- | --- | --- |"]
    by_src = collections.defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    for src, rs in sorted(by_src.items()):
        lines.append(f"| {src} | {len({r['video_id'] for r in rs})} | {len(rs)} | {hours(rs):.2f} | "
                     f"{sum(r['has_gloss'] for r in rs)} |")
    lines.append(f"| **Нийт** | {len(videos)} | {len(rows)} | {hours(rows):.2f} | "
                 f"{sum(r['has_gloss'] for r in rows)} |")
    words = [w for r in rows for w in r["text_mn"].split()]
    lines += ["",
              f"- Дохиочийн тоо: {len({r['signer_id'] for r in rows if r['signer_id']})}",
              f"- Өгүүлбэрийн дундаж урт: {sum(r['duration_s'] for r in rows) / len(rows):.1f} сек",
              f"- Монгол үгийн тоо: {len(words)}, давтагдахгүй үг: {len(set(words))}",
              f"- Gloss-ийн тоо: {sum(vocab.values())}, давтагдахгүй gloss: {len(vocab)}",
              f"- Split ({args.version}): " + ", ".join(f"{k} {len(v)} видео" for k, v in split.items())]
    (root / "03_processed" / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    ok(f"Split: {out}")


if __name__ == "__main__":
    main()
