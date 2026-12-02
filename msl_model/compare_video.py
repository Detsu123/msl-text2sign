"""Side-by-side skeleton videos for the presentation:
  Real interpreter | VQ-VAE reconstruction (true tokens) | Baseline | Proposed
Uses work/samples/NN_real.pose, NN_baseline.pose, NN_t2t.pose written by evaluate.py.

  python compare_video.py --config configs\\run1_9h.yaml
Output: work/compare/NN_compare.mp4 and NN.txt (the sentence)   (about 1-2 min)
"""
import numpy as np
import torch

from data.dataset import Standardizer
from eval.common import tokens_to_pose
from utils import base_parser, device, load_config, read_jsonl, work_dir

NAMES = (("real", "Real interpreter"), ("recon", "VQ-VAE recon (true tokens)"),
         ("baseline", "Baseline (Progressive Tr.)"), ("t2t", "Proposed (VQ + mT5)"))


def open_pose(path):
    from pose_format import Pose
    from pose_format.pose_visualizer import PoseVisualizer
    with open(path, "rb") as f:
        pose = Pose.read(f.read())
    return len(pose.body.data), PoseVisualizer(pose).draw()


def label(img, text):
    import cv2
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def main():
    import cv2
    from generate import write_pose
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=4, help="number of test sentences (max = samples saved by evaluate.py)")
    ap.add_argument("--height", type=int, default=360, help="height of each panel in pixels")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    sd, cd = wd / "samples", wd / "compare"
    cd.mkdir(exist_ok=True)
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == "test"][: args.n]

    from tokenize_poses import load_vq
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    for k, r in enumerate(rows):
        with torch.no_grad():
            xyz = tokens_to_pose(vq, std, np.asarray(r["tokens"]), dev)
        write_pose(xyz, wd / "reference.pose", cd / f"{k:02d}_recon.pose")
        (cd / f"{k:02d}.txt").write_text(r["text"], encoding="utf-8")

        paths = {"real": sd / f"{k:02d}_real.pose", "recon": cd / f"{k:02d}_recon.pose",
                 "baseline": sd / f"{k:02d}_baseline.pose", "t2t": sd / f"{k:02d}_t2t.pose"}
        panels = [(title, *open_pose(paths[key])) for key, title in NAMES if paths[key].exists()]
        T = max(n for _, n, _ in panels)
        last = [None] * len(panels)
        out = cd / f"{k:02d}_compare.mp4"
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
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 25, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        writer.release()
        print(f"  {out}  ({T / 25:.1f} s)  {r['text']}", flush=True)
    print(f"\nSaved in: {cd}")


if __name__ == "__main__":
    main()
