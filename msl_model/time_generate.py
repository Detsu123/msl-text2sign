"""Measure real inference latency per sentence (paper table 13).

  python time_generate.py --config configs\\run1_9h.yaml
Output: work/latency.md   (about 1-3 min on the GPU)
"""
import statistics
import time

import torch

from data.dataset import Standardizer
from eval.common import tokens_to_pose
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=30, help="number of test sentences")
    ap.add_argument("--beam", type=int, default=4, help="same beam as evaluate.py")
    ap.add_argument("--signer", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    from models.t2t import Text2Token
    from tokenize_poses import load_vq
    ck = load_ckpt(wd / "t2t" / "best.pt")
    model = Text2Token(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(ck["cfg"]["text_model"])
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == "test"][: args.n]
    sig = torch.tensor([args.signer], device=dev)
    print(f"Timing {len(rows)} test sentences, beam {args.beam} ...", flush=True)

    rec = []
    for i, r in enumerate([rows[0], rows[0]] + rows):          # first two runs = warm-up, not counted
        text = r["text_norm"] or r["text"]
        t0 = time.perf_counter()
        enc = tok([text], max_length=64, truncation=True, return_tensors="pt")
        ids, att = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        sync(dev)
        t1 = time.perf_counter()
        with torch.no_grad():
            model.encode_text(ids, att)
        sync(dev)
        t2 = time.perf_counter()
        with torch.no_grad():
            toks = model.generate(ids, att, sig, beam=args.beam)[0]
        sync(dev)
        t3 = time.perf_counter()
        with torch.no_grad():
            xyz = tokens_to_pose(vq, std, toks.cpu().numpy(), dev)
        sync(dev)
        t4 = time.perf_counter()
        if i < 2:
            continue
        rec.append(dict(tokenize=t1 - t0, encoder=t2 - t1, generate=t3 - t2, decode=t4 - t3,
                        n_tok=len(toks), sec=len(xyz) / 25.0))

    total = [x["tokenize"] + x["generate"] + x["decode"] for x in rec]
    steps = (("Tokenize text", [x["tokenize"] for x in rec]),
             ("mT5 text encoder", [x["encoder"] for x in rec]),
             ("Token generation (without encoder)", [x["generate"] - x["encoder"] for x in rec]),
             ("VQ-VAE decode + smoothing", [x["decode"] for x in rec]),
             ("TOTAL per sentence", total))
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    lines = [f"# Inference latency ({len(rec)} test sentences, beam {args.beam}, {gpu})", "",
             "| Step | Mean (ms) | Median (ms) | Max (ms) |", "|---|---|---|---|"]
    for name, vals in steps:
        lines.append(f"| {name} | {1000 * statistics.mean(vals):.0f} | {1000 * statistics.median(vals):.0f} | {1000 * max(vals):.0f} |")
    rtf = [t / max(x["sec"], 1e-6) for t, x in zip(total, rec)]
    lines += ["",
              f"Mean tokens per sentence: {statistics.mean(x['n_tok'] for x in rec):.1f}; "
              f"mean generated signing length: {statistics.mean(x['sec'] for x in rec):.2f} s",
              f"Real-time factor (compute time / signing time): mean {statistics.mean(rtf):.3f}, max {max(rtf):.3f}",
              "Model loading is not included. Network transfer to the browser is not measured."]
    (wd / "latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {wd / 'latency.md'}")


if __name__ == "__main__":
    main()
