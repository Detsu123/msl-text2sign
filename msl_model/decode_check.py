"""Try other ways of turning text into sign tokens WITHOUT retraining, and measure them.

Variants (pick the best on dev, then run only that one on test):
  beam4       current method used by evaluate.py (beam search, stops at EOS)
  greedy_len  greedy + length set from the text length (line fitted on the train split)
  topk5_len   top-k sampling, k=5  + length control
  topk10_len  top-k sampling, k=10 + length control
  topk10_rep  top-k sampling, k=10 + penalty for repeating the previous token + length control
  topk10_rep_ban  same as topk10_rep, but never picks "missing body part" codes (see below)
  topk10_rep_attach  topk10_rep + each hand is moved so its wrist point sits on the arm's wrist
  topk10_rep_attach70 / _attach50  the same, but the hand moves only 70% / 50% of the way
                     (hands and body are predicted separately, so the hand can drift off the arm)

"Missing" codes: when MediaPipe did not see a hand (or the body), those frames were filled with the
average pose and ignored by the VQ-VAE loss, so their codes decode to garbage (hands at the bottom
edge, shrunken body). The script measures, on train, how often each code comes from such frames,
and bans codes above --ban (default 0.5) during sampling. It also prints how often each variant uses them.

  python decode_check.py --config configs\\run1_9h.yaml --split dev --limit 200
  python decode_check.py --config configs\\run1_9h.yaml --split test --variants topk10_len
  python decode_check.py --config configs\\run1_9h.yaml --split test --variants topk10_rep,topk10_rep_attach
Output: work/decode_check_<split>.md (+ .json). On test also work/decode_samples/NN_<variant>.mp4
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
VARIANTS = {
    "beam4": dict(beam=4),
    "greedy_len": dict(topk=0),
    "topk5_len": dict(topk=5),
    "topk10_len": dict(topk=10),
    "topk10_rep": dict(topk=10, rep=2.0),
    "topk10_rep_ban": dict(topk=10, rep=2.0, ban=True),
    "topk10_rep_attach": dict(topk=10, rep=2.0, attach=1.0),
    "topk10_rep_attach70": dict(topk=10, rep=2.0, attach=0.7),
    "topk10_rep_attach50": dict(topk=10, rep=2.0, attach=0.5),
}
ARM_WRIST = {8: 6, 29: 5}          # hand's wrist point (MediaPipe hand index 0) -> body wrist (RIGHT=6, LEFT=5)


def attach_hands(xyz, w=1.0):
    """Translate each 21-point hand towards the body wrist (w=1: wrist points coincide, w=0.5: halfway)."""
    xyz = xyz.copy()
    for h0, bw in ARM_WRIST.items():
        off = w * (xyz[:, bw] - xyz[:, h0])
        xyz[:, h0:h0 + 21] += off[:, None]
    return xyz
PART_COLS = [list(range(8, 50)), list(range(0, 8)), list(range(50, 110))]   # hands, body, face (VQ order)
PART_LABEL = ["hands", "body", "face"]


def code_missing_rate(rows, store, K, down=4):
    """For each part and code: share of train frames (points) in which that part was NOT detected."""
    miss = np.zeros((3, K)); cnt = np.zeros((3, K))
    for r in rows:
        t = np.asarray(r["tokens"]).reshape(-1, 3)
        _, m = store.get(store.by_id[r["id"]])
        L = len(t)
        pad = L * down - len(m)
        if pad > 0:
            m = np.concatenate([m, np.repeat(m[-1:], pad, 0)], 0)
        m = m[: L * down].reshape(L, down, -1)
        for k, cols in enumerate(PART_COLS):
            inv = 1.0 - m[:, :, cols].mean((1, 2))            # (L,) share of undetected points
            np.add.at(miss[k], np.clip(t[:, k], 0, K - 1), inv)
            np.add.at(cnt[k], np.clip(t[:, k], 0, K - 1), 1)
    return np.where(cnt > 0, miss / np.maximum(cnt, 1), 1.0), cnt


def bad_share(tokens_list, bad):
    t = np.concatenate([np.asarray(x).reshape(-1, 3) for x in tokens_list], 0)
    K = bad.shape[1]
    return [100 * float(bad[k][np.clip(t[:, k], 0, K - 1)].mean()) for k in range(3)]


def hand_speed(xyz, mask=None):
    h = xyz[:, HANDS]
    if len(h) < 2:
        return np.nan
    m = np.ones(h.shape[:2], bool) if mask is None else np.asarray(mask)[:, HANDS].astype(bool)
    mv = m[1:] & m[:-1]
    v = np.linalg.norm(h[1:] - h[:-1], axis=-1)
    return float(v[mv].mean()) if mv.any() else np.nan


def repeat_rate(tokens):
    t = np.asarray(tokens).reshape(-1, 3)
    return float((t[1:, 0] == t[:-1, 0]).mean()) if len(t) > 1 else np.nan


@torch.no_grad()
def sample(model, ids, att, sig, lengths, topk=0, temp=1.0, rep=0.0, gen=None, ban=None):
    """Fixed-length decoding: greedy (topk=0) or top-k sampling, optional repetition penalty."""
    d = model.dec
    mem, pad = model.encode_text(ids, att)
    mem = mem.float()
    B = ids.shape[0]
    T = int(min(int(lengths.max()), d.max_len))
    tok = torch.full((B, 1, 3), d.BOS, dtype=torch.long, device=ids.device)
    for t in range(T):
        cond = getattr(d, "cond_hands", False)
        if cond:
            logits, h = d(tok, mem, pad, sig, return_h=True)
        else:
            logits = d(tok, mem, pad, sig)
        nxt = [None, None, None]
        for k in ((1, 2, 0) if cond else (0, 1, 2)):
            src = d.hand_logits(h[:, -1], nxt[1]) if (cond and k == 0) else logits[k][:, -1]
            lg = src.float()[:, : model.K].clone()     # real codes only; length is fixed
            if ban is not None:
                lg[:, ban[k]] = -float("inf")
            if rep > 0 and t > 0:
                prev = tok[:, -1, k].clamp(max=model.K - 1)
                lg.scatter_add_(1, prev[:, None], torch.full((B, 1), -rep, device=lg.device))
            if topk > 0:
                v, ix = (lg / temp).topk(topk, -1)
                c = torch.multinomial(torch.softmax(v, -1), 1, generator=gen)
                nxt[k] = ix.gather(1, c).squeeze(1)
            else:
                nxt[k] = lg.argmax(-1)
        tok = torch.cat([tok, torch.stack(nxt, -1)[:, None]], 1)
    return [tok[b, 1:1 + min(int(lengths[b]), T)] for b in range(B)]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0, help="0 = all sentences")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma separated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ban", type=float, default=0.5, help="ban codes whose train frames are missing more than this share")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    t0 = time.time()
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
    allrows = read_jsonl(wd / "tokens" / "segments.jsonl")

    # length of the token sequence as a straight line of the text length (fitted on train only)
    train = [r for r in allrows if r["split"] == "train"]
    n_txt, n_tok = [], []
    for i in range(0, len(train), 256):
        ch = train[i:i + 256]
        enc = tok([r["text_norm"] or r["text"] for r in ch], max_length=64, truncation=True)
        n_txt += [len(x) for x in enc["input_ids"]]
        n_tok += [len(r["tokens"]) for r in ch]
    a, b = np.polyfit(n_txt, n_tok, 1)
    print(f"length fit on {len(train)} train sentences: tokens = {a:.2f} * text_tokens + {b:.1f}", flush=True)

    K = int(ck["cfg"].get("K", 512))
    rate, cnt = code_missing_rate(train, store, K)
    bad = (rate > args.ban) | (cnt == 0)
    for k in range(3):                       # keep at least 50 usable codes per part
        if (~bad[k]).sum() < 50:
            bad[k] = rate[k] > np.sort(rate[k])[50]
    print("banned codes (missing > %.0f%%): " % (100 * args.ban) +
          ", ".join(f"{PART_LABEL[k]} {int(bad[k].sum())}/{K}" for k in range(3)), flush=True)
    ban_t = [torch.as_tensor(bad[k], device=dev) for k in range(3)]

    rows = [r for r in allrows if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    gts = [store.get(store.by_id[r["id"]]) for r in rows]
    g_speed = np.nanmean([hand_speed(g, m) for g, m in gts])
    batcher = Batcher(rows, tok, ck["cfg"].get("K", 512), ck["cfg"].get("max_len", 160), 64, dev)
    print(f"{args.split}: {len(rows)} sentences", flush=True)

    res = [{"name": "Real interpreter", "DTW-MJE": 0.0, "DTW-MJE hands": 0.0, "speed": 100.0, "length": 100.0,
            "repeat": 100 * float(np.nanmean([repeat_rate(r["tokens"]) for r in rows])),
            "bad": bad_share([r["tokens"] for r in rows], bad)}]
    sample_dir = wd / "decode_samples"
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        opt = VARIANTS[name]
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        toks_all = []
        for i in range(0, len(rows), 16):
            chunk = [dict(r) for r in rows[i:i + 16]]
            ids, att, _, _, sig = batcher.make(chunk)
            if "beam" in opt:
                toks_all += model.generate(ids, att, sig, beam=opt["beam"])
            else:
                L = torch.clamp(torch.round(a * att.sum(1).float() + b), min=4).long()
                toks_all += sample(model, ids, att, sig, L, opt.get("topk", 0), 1.0, opt.get("rep", 0.0), gen,
                                   ban_t if opt.get("ban") else None)
        mje, mje_h, sp, ln, rp, poses = [], [], [], [], [], []
        for t, (g, m) in zip(toks_all, gts):
            tt = t.cpu().numpy()
            xyz = tokens_to_pose(vq, std, tt, dev)
            if opt.get("attach"):
                xyz = attach_hands(xyz, float(opt["attach"]))
            mje.append(dtw_mje(xyz, g, m))
            mje_h.append(dtw_mje(xyz, g, m, HANDS))
            sp.append(hand_speed(xyz))
            ln.append(len(xyz) / max(1, len(g)))
            rp.append(repeat_rate(tt))
            if len(poses) < 4:
                poses.append(xyz)
        r = {"name": name, "DTW-MJE": float(np.mean(mje)), "DTW-MJE hands": float(np.mean(mje_h)),
             "speed": 100 * float(np.nanmean(sp)) / g_speed, "length": 100 * float(np.mean(ln)),
             "repeat": 100 * float(np.nanmean(rp)), "bad": bad_share([t.cpu().numpy() for t in toks_all], bad)}
        res.append(r)
        print(f"  {name}: MJE={r['DTW-MJE']:.4f} hands={r['DTW-MJE hands']:.4f} speed={r['speed']:.0f}% "
              f"length={r['length']:.0f}% repeat={r['repeat']:.0f}% "
              f"missing-codes hands/body={r['bad'][0]:.0f}%/{r['bad'][1]:.0f}%   [{time.time() - t0:.0f} s]", flush=True)
        if args.split == "test":
            from generate import write_pose, write_video
            sample_dir.mkdir(exist_ok=True)
            for k, xyz in enumerate(poses):
                p = sample_dir / f"{k:02d}_{name}.pose"
                write_pose(xyz, wd / "reference.pose", p)
                write_video(p, p.with_suffix(".mp4"))

    lines = [f"# Decoding check ({args.split}, {len(rows)} sentences, no retraining)", "",
             "| Variant | DTW-MJE | DTW-MJE (hands) | Hand speed (real=100%) | Length (real=100%) | Hand token repeats | Missing codes hands / body |",
             "|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['name']} | {r['DTW-MJE']:.4f} | {r['DTW-MJE hands']:.4f} | {r['speed']:.0f}% | "
                     f"{r['length']:.0f}% | {r['repeat']:.0f}% | {r['bad'][0]:.0f}% / {r['bad'][1]:.0f}% |")
    lines += ["", f"Length control: tokens = {a:.2f} * text_tokens + {b:.1f} (fitted on train)."]
    (wd / f"decode_check_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (wd / f"decode_check_{args.split}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {wd / f'decode_check_{args.split}.md'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
# [run2 patch]
