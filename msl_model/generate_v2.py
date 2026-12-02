"""Text -> sign pose with the decoding chosen in decode_check.py (no retraining needed).

Same as generate.py, but instead of beam search (which repeats one token and freezes the hands)
it uses: top-k sampling (k=10) + repetition penalty + length from the text + hands pulled 50%
towards the arm's wrist. Use this for every demo / video shown to other people.

  python generate_v2.py --config configs\\run1_9h.yaml --text "Өнөөдөр Улаанбаатарт цас орно." --out out.pose --video
  python generate_v2.py --config configs\\run1_9h.yaml --file news.txt --out-dir out --video
"""
from pathlib import Path

import numpy as np
import torch

from data.dataset import Standardizer
from data.normalize_text import normalize, split_long
from decode_check import attach_hands, sample
from eval.common import tokens_to_pose
from generate import add_transitions, write_pose, write_video
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--text")
    ap.add_argument("--file", help="one sentence per line")
    ap.add_argument("--out", default="out.pose")
    ap.add_argument("--out-dir")
    ap.add_argument("--signer", type=int, default=None, help="default: the most common signer in train")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--rep", type=float, default=2.0)
    ap.add_argument("--attach", type=float, default=0.5, help="0 = off, 1 = hand wrist exactly on arm wrist")
    ap.add_argument("--len-a", type=float, default=0.88, help="tokens = a * text_tokens + b (from decode_check)")
    ap.add_argument("--len-b", type=float, default=6.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    if not (args.text or args.file):
        ap.error("give --text or --file")
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    from models.t2t import Text2Token
    from models.text_encoder import load_tokenizer
    from tokenize_poses import load_vq
    ck = load_ckpt(wd / "t2t" / "best.pt")
    model = Text2Token(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(ck["cfg"]["text_model"])
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    rest = std.inverse(np.zeros((1, 330), np.float32))[0]
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    n_sig = model.dec.signer.num_embeddings
    if args.signer is None:
        from collections import Counter
        rows = read_jsonl(wd / "tokens" / "segments.jsonl")
        args.signer = Counter(int(r.get("signer", 0)) for r in rows if r["split"] == "train").most_common(1)[0][0]
    if not 0 <= args.signer < n_sig:
        print(f"signer {args.signer} does not exist (model has {n_sig}); using 0")
        args.signer = 0
    print(f"signer = {args.signer}")

    texts = [args.text] if args.text else [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    for n, text in enumerate(texts):
        seqs = []
        for p in split_long(normalize(text)):
            enc = tok([p], max_length=64, truncation=True, return_tensors="pt")
            ids, att = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            L = torch.clamp(torch.round(args.len_a * att.sum(1).float() + args.len_b), min=4).long()
            t = sample(model, ids, att, torch.tensor([args.signer], device=dev), L, args.topk, 1.0, args.rep, gen)[0]
            xyz = tokens_to_pose(vq, std, t.cpu().numpy(), dev)
            if args.attach > 0:
                xyz = attach_hands(xyz, args.attach)
            seqs.append(add_transitions(xyz, rest))
        xyz = np.concatenate(seqs)
        out = Path(args.out_dir) / f"{n:03d}.pose" if args.out_dir else Path(args.out)
        write_pose(xyz, wd / "reference.pose", out)
        print(f"OK {out}  ({len(xyz) / 25:.1f} s)  {text}")
        if args.video:
            write_video(out, out.with_suffix(".mp4"))
            print(f"  video: {out.with_suffix('.mp4')}")


if __name__ == "__main__":
    main()
