"""Extra analysis for the paper: why does the regression baseline get a lower DTW-MJE?

Compares on the test split:
  real interpreter, a static mean pose (no model, no motion), VQ-VAE reconstruction
  from the true tokens, the Progressive Transformer baseline and VQ + mT5,
on DTW-MJE and on how much the hands actually move.

  python motion_check.py --config configs\\run1_9h.yaml
Output: work/motion_check.md, work/motion_check.json  (about 5-15 min on the GPU)
"""
import json
import time

import numpy as np
import torch

from data.dataset import Standardizer
from data.keypoints import HAND_L, HAND_R
from data.store import Store
from eval.common import tokens_to_pose
from eval.metrics import dtw_mje
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir

HANDS = HAND_R + HAND_L


def hand_motion(xyz, mask=None):
    """(speed, spread) of the 42 hand points, in shoulder widths.
    speed  = mean displacement of a hand point between consecutive frames
    spread = mean distance of a hand point from its own average position in the sentence"""
    h = xyz[:, HANDS]
    m = np.ones(h.shape[:2], bool) if mask is None else np.asarray(mask)[:, HANDS].astype(bool)
    if len(h) < 2:
        return np.nan, np.nan
    mv = m[1:] & m[:-1]
    v = np.linalg.norm(h[1:] - h[:-1], axis=-1)
    speed = float(v[mv].mean()) if mv.any() else np.nan
    cnt = m.sum(0)
    mu = (h * m[..., None]).sum(0) / np.maximum(cnt, 1)[:, None]
    d = np.linalg.norm(h - mu[None], axis=-1)
    sel = m & (cnt > 1)[None]
    spread = float(d[sel].mean()) if sel.any() else np.nan
    return speed, spread


def summarize(name, poses, gts, t0):
    mje, mje_h, sp, sd, ln = [], [], [], [], []
    for xyz, (g, m) in zip(poses, gts):
        mje.append(dtw_mje(xyz, g, m))
        mje_h.append(dtw_mje(xyz, g, m, HANDS))
        s, d = hand_motion(xyz)
        sp.append(s)
        sd.append(d)
        ln.append(len(xyz) / max(1, len(g)))
    r = {"name": name, "DTW-MJE": float(np.mean(mje)), "DTW-MJE hands": float(np.mean(mje_h)),
         "hand speed": float(np.nanmean(sp)), "hand spread": float(np.nanmean(sd)), "length ratio": float(np.mean(ln))}
    report(r, t0)
    return r


def report(r, t0):
    print(f"  {r['name']}: MJE={r['DTW-MJE']:.4f} hands={r['DTW-MJE hands']:.4f} "
          f"speed={r['hand speed']:.5f} spread={r['hand spread']:.4f} length={r['length ratio']:.2f}"
          f"   [{time.time() - t0:.0f} s]", flush=True)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all sentences")
    ap.add_argument("--beam", type=int, default=4, help="same beam as evaluate.py")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    t0 = time.time()
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    gts = [store.get(store.by_id[r["id"]]) for r in rows]
    print(f"{args.split}: {len(rows)} sentences", flush=True)
    res = []

    # 1. real interpreter (motion only)
    sp, sd = zip(*[hand_motion(g, m) for g, m in gts])
    res.append({"name": "Real interpreter", "DTW-MJE": 0.0, "DTW-MJE hands": 0.0,
                "hand speed": float(np.nanmean(sp)), "hand spread": float(np.nanmean(sd)), "length ratio": 1.0})
    report(res[-1], t0)

    # 2. one static average pose repeated for the whole sentence (no model, no motion)
    mean_pose = std.inverse(np.zeros((1, std.mean.size), np.float32))[0]
    res.append(summarize("Static mean pose (no motion)", [np.repeat(mean_pose[None], len(g), 0) for g, _ in gts], gts, t0))

    # 3. VQ-VAE decoding of the true tokens = best the token route can do
    from tokenize_poses import load_vq
    vq = load_vq(wd, dev)
    with torch.no_grad():
        rec = [tokens_to_pose(vq, std, np.asarray(r["tokens"]), dev) for r in rows]
    res.append(summarize("VQ-VAE reconstruction (true tokens)", rec, gts, t0))
    del rec

    # 4. Progressive Transformer baseline (same code path as evaluate.py)
    if (wd / "baseline" / "best.pt").exists():
        from models.baseline import ProgressiveTransformer
        from train_baseline import PoseBatcher, dev_generate
        ck = load_ckpt(wd / "baseline" / "best.pt")
        m = ProgressiveTransformer(**ck["cfg"]).to(dev)
        m.load_state_dict(ck["model"])
        tok = load_tokenizer(ck["cfg"]["text_model"])
        stride = ck.get("frame_stride", 2)
        pb = PoseBatcher(store, std, tok, stride, ck["cfg"].get("max_frames", 300), 64, dev)
        _, poses = dev_generate(m, pb, [store.by_id[r["id"]] for r in rows], std, None, None, dev, stride)
        res.append(summarize("Progressive Transformer (baseline)", poses, gts, t0))
        del m, poses
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 5. proposed VQ + mT5 (same code path as evaluate.py)
    if (wd / "t2t" / "best.pt").exists():
        from models.t2t import Text2Token
        from train_t2t import Batcher
        ck = load_ckpt(wd / "t2t" / "best.pt")
        m = Text2Token(**ck["cfg"]).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        tok = load_tokenizer(ck["cfg"]["text_model"])
        batcher = Batcher(rows, tok, ck["cfg"].get("K", 512), ck["cfg"].get("max_len", 160), 64, dev)
        poses = []
        for i in range(0, len(rows), 16):
            chunk = [dict(r, tokens=r.get("tokens") or [[0, 0, 0]]) for r in rows[i:i + 16]]
            ids, att, _, _, sig = batcher.make(chunk)
            with torch.no_grad():
                toks = m.generate(ids, att, sig, beam=args.beam)
                poses += [tokens_to_pose(vq, std, t.cpu().numpy(), dev) for t in toks]
        res.append(summarize(f"VQ + mT5, beam {args.beam} (proposed)", poses, gts, t0))

    g = res[0]
    lines = [f"# Motion check ({args.split}, {len(rows)} sentences)", "",
             "| Model | DTW-MJE | DTW-MJE (hands) | Hand speed (real=100%) | Hand spread (real=100%) | Length (real=100%) |",
             "|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['name']} | {r['DTW-MJE']:.4f} | {r['DTW-MJE hands']:.4f} | "
                     f"{100 * r['hand speed'] / g['hand speed']:.0f}% | {100 * r['hand spread'] / g['hand spread']:.0f}% | "
                     f"{100 * r['length ratio']:.0f}% |")
    lines += ["", f"Real interpreter: hand speed {g['hand speed']:.5f}, hand spread {g['hand spread']:.4f} "
                  "(shoulder widths per frame / shoulder widths)."]
    (wd / "motion_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (wd / "motion_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {wd / 'motion_check.md'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
