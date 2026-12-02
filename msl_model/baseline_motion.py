"""Does the baseline win DTW-MJE by moving less? Hand speed and length of every model on test.

Rows:
  Real interpreter        reference (speed 100%, length 100%)
  Static mean pose        the average pose, not moving at all, as long as the real sentence
  Baseline (Prog. Tr.)    work/baseline/best.pt
DTW-MJE and hand speed are computed exactly like decode_check.py, so the numbers can be put
next to the "topk10_rep_attach50" row from decode_check_test.md.

  python baseline_motion.py --config configs\\run1_9h.yaml --cpu      (while the GPU is busy training)
  python baseline_motion.py --config configs\\run2.yaml               (after training)
Output: work/baseline_motion.md
"""
import numpy as np
import torch

from data.dataset import Standardizer
from data.store import Store
from decode_check import HANDS, hand_speed
from eval.metrics import dtw_mje
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir


def stats(name, poses, gts, g_speed):
    mje = [dtw_mje(x, g, m) for x, (g, m) in zip(poses, gts)]
    mje_h = [dtw_mje(x, g, m, HANDS) for x, (g, m) in zip(poses, gts)]
    sp = [hand_speed(x) for x in poses]
    ln = [len(x) / max(1, len(g)) for x, (g, _) in zip(poses, gts)]
    r = {"name": name, "mje": float(np.mean(mje)), "mje_h": float(np.mean(mje_h)),
         "speed": 100 * float(np.nanmean(sp)) / g_speed, "length": 100 * float(np.mean(ln))}
    print(f"  {name}: MJE={r['mje']:.4f} hands={r['mje_h']:.4f} speed={r['speed']:.0f}% length={r['length']:.0f}%", flush=True)
    return r


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cpu", action="store_true", help="run on CPU (use while the GPU is training)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = torch.device("cpu") if args.cpu else device()
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == args.split]
    gts = [store.get(store.by_id[r["id"]]) for r in rows]
    g_speed = float(np.nanmean([hand_speed(g, m) for g, m in gts]))
    print(f"{args.split}: {len(rows)} sentences, device {dev}", flush=True)

    res = [{"name": "Real interpreter", "mje": 0.0, "mje_h": 0.0, "speed": 100.0, "length": 100.0}]
    mean_pose = std.inverse(np.zeros((1, 330), np.float32))[0]
    res.append(stats("Static mean pose", [np.repeat(mean_pose[None], len(g), 0) for g, _ in gts], gts, g_speed))

    from models.baseline import ProgressiveTransformer
    from train_baseline import PoseBatcher, dev_generate
    ck = load_ckpt(wd / "baseline" / "best.pt")
    m = ProgressiveTransformer(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["model"])
    tok = load_tokenizer(ck["cfg"]["text_model"])
    stride = ck.get("frame_stride", 2)
    pb = PoseBatcher(store, std, tok, stride, ck["cfg"].get("max_frames", 300), 64, dev)
    _, poses = dev_generate(m, pb, [store.by_id[r["id"]] for r in rows], std, None, None, dev, stride)
    res.append(stats("Baseline (Progressive Tr.)", poses, gts, g_speed))

    lines = [f"# Motion check ({args.split}, {len(rows)} sentences)", "",
             "| Model | DTW-MJE | DTW-MJE (hands) | Hand speed (real=100%) | Length (real=100%) |", "|---|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['mje']:.4f} | {r['mje_h']:.4f} | {r['speed']:.0f}% | {r['length']:.0f}% |" for r in res]
    lines += ["", "Compare with the topk10_rep_attach50 row of decode_check_test.md (same metrics).",
              "If the static mean pose gets a DTW-MJE close to the models, DTW-MJE mostly rewards standing still."]
    (wd / "baseline_motion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
