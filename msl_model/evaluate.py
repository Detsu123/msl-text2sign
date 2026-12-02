"""АЛХАМ 7. Test хэсэг дээр бүх загварыг үнэлж, өгүүллийн X бүлгийн хүснэгтийг гаргах.

  python evaluate.py --config configs/default.yaml
  python evaluate.py --split dev --limit 200 --beam 4
Үр дүн: work/results.md (өгүүлэлд шууд хуулах хүснэгт), work/results.json, work/samples/*.pose
"""
import json

import numpy as np
import torch

from data.dataset import Standardizer
from data.keypoints import HAND_L, HAND_R
from data.store import Store
from eval.common import backtranslate, load_backtrans, tokens_to_pose
from eval.metrics import dtw_mje, text_metrics
from models.text_encoder import load_tokenizer
from utils import base_parser, device, load_ckpt, load_config, read_jsonl, work_dir

HANDS = HAND_R + HAND_L


def score(name, poses, rows, store, bt, bt_tok, std, dev, real=False):
    res = {"model": name}
    if not real:
        mje, mje_h = [], []
        for xyz, r in zip(poses, rows):
            g, m = store.get(store.by_id[r["id"]])
            mje.append(dtw_mje(xyz, g, m))
            mje_h.append(dtw_mje(xyz, g, m, HANDS))
        res["DTW-MJE"] = round(float(np.mean(mje)), 4)
        res["DTW-MJE (гар)"] = round(float(np.mean(mje_h)), 4)
    else:
        res["DTW-MJE"], res["DTW-MJE (гар)"] = 0.0, 0.0
    if bt is not None:
        hyps = backtranslate(bt, bt_tok, std, poses, dev)
        res.update(text_metrics(hyps, [r["text_norm"] or r["text"] for r in rows]))
        res["_hyps"] = hyps[:20]
    print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in res.items() if not k.startswith("_") and k != "model"), flush=True)
    return res


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = бүгд")
    ap.add_argument("--beam", type=int, default=1, help="t2t-ийн цацрагийн хайлтын өргөн (1 = шунахай)")
    ap.add_argument("--samples", type=int, default=8, help="хэдэн жишээг .pose болгон хадгалах")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments")
    rows = [r for r in read_jsonl(wd / "tokens" / "segments.jsonl") if r["split"] == args.split] \
        if (wd / "tokens" / "segments.jsonl").exists() else \
        [dict(id=r["id"], text=r["text"], text_norm=r["text_norm"], signer=r["signer"]) for r in store.rows if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    print(f"{args.split}: {len(rows)} өгүүлбэр")
    bt, bt_tok = load_backtrans(wd, dev)
    if bt is None:
        print("⚠ Буцаах орчуулгын загвар алга: BLEU, chrF тооцохгүй")
    results, gen = [], {}

    real = [store.get(store.by_id[r["id"]])[0] for r in rows]
    results.append(score("Бодит хэлмэрч (дээд хязгаар)", real, rows, store, bt, bt_tok, std, dev, real=True))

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
        gen["baseline"] = poses
        results.append(score("Progressive Transformer (суурь)", poses, rows, store, bt, bt_tok, std, dev))
        del m
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    if (wd / "t2t" / "best.pt").exists():
        from models.t2t import Text2Token
        from tokenize_poses import load_vq
        from train_t2t import Batcher
        ck = load_ckpt(wd / "t2t" / "best.pt")
        m = Text2Token(**ck["cfg"]).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        vq = load_vq(wd, dev)
        tok = load_tokenizer(ck["cfg"]["text_model"])
        batcher = Batcher(rows, tok, ck["cfg"].get("K", 512), ck["cfg"].get("max_len", 160), 64, dev)
        poses = []
        for i in range(0, len(rows), 16):
            chunk = [dict(r, tokens=r.get("tokens") or [[0, 0, 0]]) for r in rows[i:i + 16]]
            ids, att, _, _, sig = batcher.make(chunk)
            with torch.no_grad():
                toks = m.generate(ids, att, sig, beam=args.beam)
            poses += [tokens_to_pose(vq, std, t.cpu().numpy(), dev) for t in toks]
        gen["t2t"] = poses
        results.append(score(f"Санал болгож буй (VQ + mT5){', beam ' + str(args.beam) if args.beam > 1 else ''}",
                             poses, rows, store, bt, bt_tok, std, dev))

    # --- хүснэгт ---
    cols = ["DTW-MJE", "DTW-MJE (гар)", "BLEU4", "chrF"]
    lines = [f"# Үр дүн ({args.split}, {len(rows)} өгүүлбэр)", "",
             "| Загвар | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in results:
        lines.append(f"| {r['model']} | " + " | ".join(str(r.get(k, "—")) for k in cols) + " |")
    lines += ["", "DTW-MJE: мөрний өргөнөөр нормчилсон координат дахь үений дундаж алдаа (бага байх тусам сайн).",
              "BLEU-4, chrF: буцаах орчуулгын загвараар позыг текст болгож эх өгүүлбэртэй харьцуулсан (их байх тусам сайн)."]
    (wd / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (wd / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))

    # --- жишээ .pose файлууд ---
    if args.samples and (wd / "reference.pose").exists():
        from generate import write_pose
        sd = wd / "samples"
        sd.mkdir(exist_ok=True)
        for k, r in enumerate(rows[: args.samples]):
            write_pose(real[k], wd / "reference.pose", sd / f"{k:02d}_real.pose")
            for name, poses in gen.items():
                write_pose(poses[k], wd / "reference.pose", sd / f"{k:02d}_{name}.pose")
            (sd / f"{k:02d}.txt").write_text(r["text"], encoding="utf-8")
        print(f"Жишээ: {sd}")


if __name__ == "__main__":
    main()
