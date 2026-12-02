"""Side-by-side like compare_video.py, but with the NEW decoding as "Proposed":
  Real interpreter | VQ-VAE recon (true tokens) | Baseline (Progressive Tr.) | Proposed (VQ + mT5, new decoding)
for the first 4 test sentences. Add --with-old to also show the old beam4 output as a 5th panel.

Needs the .pose files from:
  python decode_check.py --config configs\\run1_9h.yaml --split test --variants beam4,topk10_rep_attach50

  python compare_new.py --config configs\\run1_9h.yaml
Output: work/compare_new/NN_compare.mp4 and NN_compare.png (one frame from the middle)
"""
import numpy as np
import torch

from compare_video import label, open_pose
from data.dataset import Standardizer
from data.store import Store
from eval.common import tokens_to_pose
from utils import base_parser, device, load_config, read_jsonl, work_dir

PANELS = (("real", "Real interpreter"), ("recon", "VQ-VAE recon (true tokens)"),
          ("baseline", "Baseline (Progressive Tr.)"), ("new", "Proposed (VQ + mT5)"), ("old", "Proposed, old beam4"))


def main():
    import cv2
    from generate import write_pose
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--with-old", action="store_true", help="also show the old beam4 output")
    ap.add_argument("--new", default="topk10_rep_attach50", help="variant name used in decode_samples")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    ds, sd, out_dir = wd / "decode_samples", wd / "samples", wd / "compare_new"
    dev = device()
    from tokenize_poses import load_vq
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    out_dir.mkdir(exist_ok=True)
    store = Store(wd / "segments")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == "test"][: args.n]

    for k, r in enumerate(rows):
        real = sd / f"{k:02d}_real.pose"            # same file compare_video.py uses
        if not real.exists():
            real = out_dir / f"{k:02d}_real.pose"
            xyz, _ = store.get(store.by_id[r["id"]])
            write_pose(xyz, wd / "reference.pose", real)
        recon = out_dir / f"{k:02d}_recon.pose"
        with torch.no_grad():
            write_pose(tokens_to_pose(vq, std, np.asarray(r["tokens"]), dev), wd / "reference.pose", recon)
        paths = {"real": real, "recon": recon, "baseline": sd / f"{k:02d}_baseline.pose",
                 "new": ds / f"{k:02d}_{args.new}.pose"}
        if args.with_old:
            paths["old"] = ds / f"{k:02d}_beam4.pose"
        if not paths["baseline"].exists():
            print(f"  ({k:02d}: no baseline sample, showing without it)")
            paths.pop("baseline")
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            print(f"  skip {k:02d}: missing {missing}")
            continue
        panels = [(title, *open_pose(paths[key])) for key, title in PANELS if key in paths]
        T = max(n for _, n, _ in panels)
        last = [None] * len(panels)
        mp4 = out_dir / f"{k:02d}_compare.mp4"
        writer = None
        for t in range(T):
            imgs = []
            for i, (title, n, gen) in enumerate(panels):
                if t < n:
                    try:
                        fr = next(gen)
                        h, w = fr.shape[:2]
                        last[i] = cv2.resize(fr[:, :, :3], (int(w * args.height / h), args.height))
                    except StopIteration:
                        pass
                imgs.append(label(last[i], title + ("" if t < n else " (done)")))
            frame = np.ascontiguousarray(np.hstack(imgs))
            if writer is None:
                writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            if t == min(n for _, n, _ in panels) // 2:
                cv2.imwrite(str(mp4.with_suffix(".png")), frame)
        writer.release()
        print(f"  {mp4}  ({T / 25:.1f} s)  {r['text']}", flush=True)
    print(f"\nSaved in: {out_dir}")


if __name__ == "__main__":
    main()
