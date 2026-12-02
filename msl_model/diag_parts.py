"""Find WHICH part of the generated pose breaks (hands / body), with numbers instead of screenshots.

For the first N test sentences it builds poses in several ways and measures simple body geometry:
  real          the real interpreter (MediaPipe)
  recon         VQ-VAE decode of the real tokens
  pred          our model (topk10_rep), all three parts generated
  pred_hands    real body+face tokens, generated hand tokens
  pred_body     real hands+face tokens, generated body tokens
Generated sequences use the real token length here so parts can be mixed.

Measures (shoulder-normalised units, real interpreter is the reference):
  shoulder_w    distance between the shoulders (should be ~1.0)
  wrist_y       how far the wrists are below the neck
  hand_y        how far the hand centres are below the neck
  hand_wrist    distance between the arm's wrist point and the hand's centre (small = hand attached to arm)

  python diag_parts.py --config configs\\run1_9h.yaml --n 100
Output: printed table + work/diag_parts.md, and work/diag_parts/00_<way>.mp4 for the first sentence.
"""
import numpy as np
import torch

from data.dataset import Standardizer
from data.store import Store
from decode_check import VARIANTS, sample
from eval.common import tokens_to_pose
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir

L_SH, R_SH, L_WR, R_WR, NECK = 1, 2, 5, 6, 7
HAND_R, HAND_L = list(range(8, 29)), list(range(29, 50))


def geometry(xyz, mask=None):
    m = np.ones(xyz.shape[:2], bool) if mask is None else mask
    out = {}
    ok = m[:, L_SH] & m[:, R_SH]
    out["shoulder_w"] = np.linalg.norm(xyz[ok, L_SH, :2] - xyz[ok, R_SH, :2], axis=-1)
    wy, hy, hw = [], [], []
    for wr, hand in ((R_WR, HAND_R), (L_WR, HAND_L)):
        okw = m[:, wr] & m[:, NECK]
        wy.append(xyz[okw, wr, 1] - xyz[okw, NECK, 1])
        okh = m[:, hand].all(1) & m[:, NECK]
        hc = xyz[:, hand, :2].mean(1)
        hy.append(hc[okh, 1] - xyz[okh, NECK, 1])
        okhw = okh & m[:, wr]
        hw.append(np.linalg.norm(hc[okhw] - xyz[okhw, wr, :2], axis=-1))
    out["wrist_y"], out["hand_y"], out["hand_wrist"] = (np.concatenate(v) for v in (wy, hy, hw))
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    from models.t2t import Text2Token
    from tokenize_poses import load_vq
    from train_t2t import Batcher
    ck = load_ckpt(wd / "t2t" / "best.pt")
    model = Text2Token(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(ck["cfg"]["text_model"])
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == "test"][: args.n]
    batcher = Batcher(rows, tok, ck["cfg"].get("K", 512), ck["cfg"].get("max_len", 160), 64, dev)
    opt = VARIANTS["topk10_rep"]
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    preds = []
    for i in range(0, len(rows), 16):
        chunk = rows[i:i + 16]
        ids, att, _, _, sig = batcher.make(chunk)
        L = torch.tensor([len(r["tokens"]) for r in chunk], device=dev)
        preds += [t.cpu().numpy() for t in sample(model, ids, att, sig, L, opt["topk"], 1.0, opt["rep"], gen)]
    print(f"generated {len(preds)} test sentences", flush=True)

    ways = ["real", "recon", "pred", "pred_hands", "pred_body"]
    stats = {w: {} for w in ways}
    first = {}
    for r, p in zip(rows, preds):
        g, m = store.get(store.by_id[r["id"]])
        real_t = np.asarray(r["tokens"]).reshape(-1, 3)
        n = min(len(real_t), len(p))
        rt, pt = real_t[:n], np.asarray(p).reshape(-1, 3)[:n]
        mix_h, mix_b = rt.copy(), rt.copy()
        mix_h[:, 0] = pt[:, 0]
        mix_b[:, 1] = pt[:, 1]
        poses = {"real": (g, m), "recon": (tokens_to_pose(vq, std, rt, dev), None),
                 "pred": (tokens_to_pose(vq, std, pt, dev), None),
                 "pred_hands": (tokens_to_pose(vq, std, mix_h, dev), None),
                 "pred_body": (tokens_to_pose(vq, std, mix_b, dev), None)}
        for w, (xyz, mk) in poses.items():
            for k, v in geometry(xyz, mk).items():
                stats[w].setdefault(k, []).append(v)
        if not first:
            first = {w: xyz for w, (xyz, _) in poses.items()}

    keys = ["shoulder_w", "wrist_y", "hand_y", "hand_wrist"]
    lines = [f"# Which part breaks? (test, {len(rows)} sentences, median values)", "",
             "| Way | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for w in ways:
        vals = []
        for k in keys:
            a = np.concatenate(stats[w].get(k, [np.array([])]))
            vals.append(f"{np.median(a):.2f}" if len(a) else "-")
        lines.append(f"| {w} | " + " | ".join(vals) + " |")
    lines += ["", "Read it like this: a row far from `real` in some column shows the broken part.",
              "If `pred_body` is bad but `pred_hands` is fine, the body tokens are the problem, and the other way round."]
    text = "\n".join(lines)
    print("\n" + text)
    (wd / "diag_parts.md").write_text(text + "\n", encoding="utf-8")

    try:
        from generate import write_pose, write_video
        out = wd / "diag_parts"
        out.mkdir(exist_ok=True)
        for w, xyz in first.items():
            p = out / f"00_{w}.pose"
            write_pose(xyz, wd / "reference.pose", p)
            write_video(p, p.with_suffix(".mp4"))
        print(f"videos: {out}")
    except Exception as e:  # videos are optional
        print(f"(videos skipped: {e})")


if __name__ == "__main__":
    main()
