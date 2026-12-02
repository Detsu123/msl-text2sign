"""No-training check: how much hand speed does the smoothing filter after the VQ-VAE take away?

tokens_to_pose() runs a One-Euro filter (min_cutoff 1.0, beta 0.05) on every decoded pose, but the
real poses were already smoothed with the same filter in prepare, so the output is smoothed twice.
This compares filter settings on the VQ-VAE reconstruction (true tokens) and on the main decoding
(top-k 10 + rep 2.0 + length from text + hands attached 70%). The tokens are made once and reused,
so only the filter changes between rows.

Run on DEV to choose (do not choose on test):
  python smooth_check.py --config configs\\run2.yaml
Output: work/smooth_check_dev.md   (about 3-5 min on the GPU)
"""
import numpy as np
import torch

from data.dataset import Standardizer
from data.process import OneEuro
from data.store import Store
from decode_check import HANDS, attach_hands, hand_speed, sample
from eval.common import tokens_to_pose
from eval.metrics import dtw_mje
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir

FILTERS = (("off", None), ("default (1.0, 0.05)", (1.0, 0.05)), ("light (2.0, 0.1)", (2.0, 0.1)),
           ("very light (4.0, 0.3)", (4.0, 0.3)))


def decode(vq, std, toks, dev, f, attach=0.0):
    xyz = tokens_to_pose(vq, std, toks, dev, smooth=False)
    if f is not None:
        xyz = OneEuro(freq=25, min_cutoff=f[0], beta=f[1])(xyz.reshape(len(xyz), -1)).reshape(xyz.shape)
    if attach > 0:
        xyz = attach_hands(xyz, attach)
    return xyz.astype(np.float32)


def stats(poses, gts, g_speed):
    return (float(np.mean([dtw_mje(x, g, m) for x, (g, m) in zip(poses, gts)])),
            float(np.mean([dtw_mje(x, g, m, HANDS) for x, (g, m) in zip(poses, gts)])),
            100 * float(np.nanmean([hand_speed(x) for x in poses])) / g_speed,
            100 * float(np.mean([len(x) / max(1, len(g)) for x, (g, _) in zip(poses, gts)])))


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--attach", type=float, default=0.7)
    ap.add_argument("--len-a", type=float, default=0.86)
    ap.add_argument("--len-b", type=float, default=7.2)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    from models.t2t import Text2Token
    from tokenize_poses import load_vq
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments")
    vq = load_vq(wd, dev)
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    gts = [store.get(store.by_id[r["id"]]) for r in rows]
    g_speed = float(np.nanmean([hand_speed(g, m) for g, m in gts]))

    ck = load_ckpt(wd / "t2t" / "best.pt")
    model = Text2Token(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(ck["cfg"]["text_model"])
    n_sig = model.dec.signer.num_embeddings
    gen = torch.Generator(device=dev).manual_seed(0)
    print(f"{args.split}: {len(rows)} sentences, generating tokens once ...", flush=True)
    pred = []
    with torch.no_grad():
        for r in rows:
            enc = tok([r["text_norm"] or r["text"]], max_length=64, truncation=True, return_tensors="pt")
            ids, att = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            L = torch.clamp(torch.round(args.len_a * att.sum(1).float() + args.len_b), min=4).long()
            s = int(r.get("signer", 0))
            sig = torch.tensor([s if 0 <= s < n_sig else 0], device=dev)
            pred.append(sample(model, ids, att, sig, L, 10, 1.0, 2.0, gen)[0].cpu().numpy())

    lines = [f"# Smoothing check ({args.split}, {len(rows)} sentences, no retraining)", "",
             "| Output | Filter (min_cutoff, beta) | DTW-MJE | DTW-MJE (hands) | Hand speed (real=100%) | Length |",
             "|---|---|---|---|---|---|"]
    with torch.no_grad():
        for what, toks_list, att_w in (("VQ-VAE recon (true tokens)", [np.asarray(r["tokens"]) for r in rows], 0.0),
                                       ("Proposed, main decoding", pred, args.attach)):
            for fname, f in FILTERS:
                m, mh, sp, ln = stats([decode(vq, std, t, dev, f, att_w) for t in toks_list], gts, g_speed)
                print(f"  {what} | {fname}: MJE={m:.4f} hands={mh:.4f} speed={sp:.0f}% length={ln:.0f}%", flush=True)
                lines.append(f"| {what} | {fname} | {m:.4f} | {mh:.4f} | {sp:.0f}% | {ln:.0f}% |")
    lines += ["", "default = what tokens_to_pose uses now. Pick on dev; if a lighter filter keeps DTW-MJE",
              "about the same and raises hand speed, use it and run test once."]
    out = wd / f"smooth_check_{args.split}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
