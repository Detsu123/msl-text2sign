"""АЛХАМ 6. Суурь загвар: глоссгүй Progressive Transformer сургах.

  python train_baseline.py --config configs/default.yaml
Үр дүн: work/baseline/best.pt
"""
import numpy as np
import torch

from data.dataset import Standardizer, length_buckets
from data.keypoints import HAND_L, HAND_R
from data.store import Store
from eval.common import backtranslate, load_backtrans, load_signers
from eval.metrics import dtw_mje, text_metrics
from models.baseline import ProgressiveTransformer, pt_loss
from models.t2t import lr_lambda
from models.text_encoder import load_tokenizer
from utils import Logger, autocast, base_parser, device, load_ckpt, load_config, save_ckpt, set_seed, work_dir


def model_kwargs(c, n_signers, vocab_size=None):
    keys = ("text_model", "d", "layers", "heads", "ff", "dropout", "max_frames", "grad_ckpt")
    kw = {k: c[k] for k in keys if k in c}
    kw["n_signers"] = n_signers
    if vocab_size:
        kw["vocab_size"] = vocab_size
    return kw


class PoseBatcher:
    def __init__(self, store, std, tok, stride, max_frames, max_text, dev):
        self.store, self.std, self.tok, self.stride = store, std, tok, stride
        self.max_frames, self.max_text, self.dev = max_frames, max_text, dev

    def get(self, i):
        xyz, mask = self.store.get(i)
        x, m = self.std(xyz[:: self.stride], mask[:: self.stride])
        return x[: self.max_frames], m[: self.max_frames]

    def make(self, idxs, noise=0.0, rng=None):
        rows = [self.store.rows[i] for i in idxs]
        enc = self.tok([r["text_norm"] or r["text"] for r in rows], max_length=self.max_text, truncation=True,
                       padding=True, return_tensors="pt")
        seqs = [self.get(i) for i in idxs]
        L = max(len(x) for x, _ in seqs)
        B = len(seqs)
        tgt = np.zeros((B, L, 330), np.float32)
        msk = np.zeros((B, L, 330), bool)
        cnt = np.zeros((B, L), np.float32)
        pad = np.ones((B, L), bool)
        for b, (x, m) in enumerate(seqs):
            n = len(x)
            tgt[b, :n], msk[b, :n], pad[b, :n] = x, m, False
            cnt[b, :n] = np.linspace(0, 1, n) if n > 1 else 1.0
        inp = np.concatenate([np.zeros((B, 1, 331), np.float32),
                              np.concatenate([tgt, cnt[..., None]], -1)[:, :-1]], 1)
        if noise and rng is not None:
            inp[..., :330] += rng.normal(0, noise, inp[..., :330].shape).astype(np.float32)
        sig = torch.tensor([int(r.get("signer", 0)) for r in rows])
        d = self.dev
        t = lambda a: torch.from_numpy(a).to(d)
        return (enc["input_ids"].to(d), enc["attention_mask"].to(d), t(inp), t(tgt), t(msk), t(cnt), t(pad), sig.to(d))


@torch.no_grad()
def dev_generate(model, pb, idxs, std, bt, bt_tok, dev, stride):
    model.eval()
    hands = HAND_R + HAND_L
    poses, mje, mje_h = [], [], []
    for i in range(0, len(idxs), 16):
        chunk = idxs[i:i + 16]
        ids, att, _, _, _, _, _, sig = pb.make(chunk)
        with autocast(dev):
            outs = model.generate(ids, att, sig)
        for j, y in zip(chunk, outs):
            y = y.float().cpu().numpy()
            if stride > 1:   # 25 кадр/сек руу буцааж сунгана
                T = len(y)
                src = np.linspace(0, T - 1, max(2, T * stride))
                i0 = np.floor(src).astype(int)
                i1 = np.minimum(i0 + 1, T - 1)
                w = (src - i0)[:, None]
                y = y[i0] * (1 - w) + y[i1] * w
            xyz = std.inverse(y)
            gxyz, gmask = pb.store.get(j)
            mje.append(dtw_mje(xyz, gxyz, gmask))
            mje_h.append(dtw_mje(xyz, gxyz, gmask, hands))
            poses.append(xyz)
    out = {"dtw_mje": float(np.mean(mje)), "dtw_mje_hands": float(np.mean(mje_h))}
    if bt is not None:
        rows = [pb.store.rows[j] for j in idxs]
        hyps = backtranslate(bt, bt_tok, std, poses, dev)
        out.update(text_metrics(hyps, [r["text_norm"] or r["text"] for r in rows]))
    model.train()
    return out, poses


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    c = cfg["baseline"]
    set_seed(cfg.get("seed", 42))
    wd = work_dir(cfg)
    out = wd / "baseline"
    log = Logger(out, cfg)
    dev = device()
    rng = np.random.default_rng(cfg.get("seed", 42))
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments").to_memory()
    train = [i for i, r in enumerate(store.rows) if r["split"] == "train"
             and (r.get("verified", True) or not c.get("only_verified"))]  # true: текст нь засаагүй өгүүлбэрийг хасна
    dv = [i for i, r in enumerate(store.rows) if r["split"] == "dev"]
    n_signers = len(load_signers(wd))
    tok = load_tokenizer(c["text_model"])
    vocab = len(tok) if c["text_model"] == "tiny" else None
    model = ProgressiveTransformer(**model_kwargs(c, n_signers, vocab)).to(dev)
    stride = c.get("frame_stride", 2)
    pb = PoseBatcher(store, std, tok, stride, c.get("max_frames", 300), c.get("max_text", 64), dev)
    bt, bt_tok = load_backtrans(wd, dev)
    metric = "chrF" if bt is not None else "dtw_mje"
    dev_gen = sorted(np.random.default_rng(0).choice(dv, min(len(dv), c.get("dev_gen_n", 100)), replace=False).tolist()) if dv else []

    steps = c.get("steps", 40000)
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("text.")],
                            lr=c.get("lr", 3e-4), weight_decay=c.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(c.get("warmup", 2000), steps))
    bs = c.get("batch", 32)
    unfreeze_at = c.get("freeze_epochs", 5) * max(1, len(train) // bs)
    start, best, unfrozen = 0, None, False

    def unfreeze():
        params = model.text.unfreeze_top(c.get("unfreeze_layers", 4))
        opt.add_param_group({"params": params, "lr": c.get("encoder_lr", 1e-5), "initial_lr": c.get("encoder_lr", 1e-5)})
        sched.base_lrs.append(c.get("encoder_lr", 1e-5))
        sched.lr_lambdas.append(sched.lr_lambdas[0])

    if args.resume and (out / "last.pt").exists():
        ck = load_ckpt(out / "last.pt")
        if ck.get("unfrozen"):
            unfreeze()
            unfrozen = True
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck.get("best")

    lens = [store.rows[i]["length"] for i in train]
    queue, run = [], {"loss": 0.0, "l1": 0.0, "n": 0}
    model.train()
    for step in range(start, steps):
        if not unfrozen and step >= unfreeze_at:
            unfreeze()
            unfrozen = True
            log.info("Кодлогчийн дээд давхаргуудыг сургаж эхэллээ")
        if not queue:
            queue = [list(b) for b in length_buckets(lens, bs, rng)]
        idxs = [train[k] for k in queue.pop()]
        ids, att, inp, tgt, msk, cnt, pad, sig = pb.make(idxs, c.get("input_noise", 0.05), rng)
        with autocast(dev):
            pred = model(ids, att, inp, sig, pad)
        loss, parts = pt_loss(pred, tgt, msk, cnt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        run["loss"] += loss.item()
        run["l1"] += parts["l1"]
        run["n"] += 1
        if (step + 1) % c.get("log_every", 100) == 0:
            n = run.pop("n")
            log.log(step + 1, **{k: v / n for k, v in run.items()}, lr=sched.get_last_lr()[0])
            run = {"loss": 0.0, "l1": 0.0, "n": 0}
        if dev_gen and ((step + 1) % c.get("gen_every", 5000) == 0 or step + 1 == steps):
            ev, _ = dev_generate(model, pb, dev_gen, std, bt, bt_tok, dev, stride)
            log.log(step + 1, **{"dev_" + k: v for k, v in ev.items()})
            score = ev[metric]
            better = best is None or (score > best if metric == "chrF" else score < best)
            state = dict(model=model.state_dict(), cfg=model_kwargs(c, n_signers, vocab), step=step + 1,
                         frame_stride=stride, unfrozen=unfrozen)
            if better:
                best = score
                save_ckpt(out / "best.pt", **state, best=best)
                log.info(f"  ✔ шинэ хамгийн сайн загвар: {metric}={score:.4f}")
            save_ckpt(out / "last.pt", **state, best=best, opt=opt.state_dict(), sched=sched.state_dict())
    log.info(f"Дууслаа. Хамгийн сайн {metric}: {best}")


if __name__ == "__main__":
    main()
