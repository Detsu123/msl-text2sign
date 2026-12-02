"""АЛХАМ 5. Текстээс дохионы токен үүсгэх трансформер сургах (2-р үе шат).

  python train_t2t.py --config configs/default.yaml
  python train_t2t.py --resume
Шат дараалал: (1) mnsl.mn толь дээр t2t.dict_steps алхам, (2) мэдээний өгүүлбэр + 10% толь.
Кодлогчийг эхний t2t.freeze_epochs эринд хөлдөөж, дараа нь дээд 4 давхаргыг 1e-5 хурдтай сургана.
Үр дүн: work/t2t/best.pt (dev chrF, буцаах орчуулга байхгүй бол dev DTW-MJE-ээр сонгоно)
"""
import numpy as np
import torch

from data.dataset import Standardizer, length_buckets
from data.keypoints import HAND_L, HAND_R
from data.store import Store
from eval.common import backtranslate, load_backtrans, load_signers, tokens_to_pose
from eval.metrics import dtw_mje, text_metrics
from models.t2t import Text2Token, corrupt, lr_lambda, t2t_loss
from models.text_encoder import load_tokenizer
from tokenize_poses import load_vq
from utils import Logger, autocast, base_parser, device, load_ckpt, load_config, read_jsonl, save_ckpt, set_seed, work_dir


def model_kwargs(c, n_signers, vocab_size=None):
    keys = ("text_model", "K", "d", "layers", "heads", "ff", "dropout", "max_len", "grad_ckpt", "cond_hands")
    kw = {k: c[k] for k in keys if k in c}
    kw["n_signers"] = n_signers
    if vocab_size:
        kw["vocab_size"] = vocab_size
    return kw


class Batcher:
    def __init__(self, rows, tok, K, max_len, max_text, dev):
        self.rows, self.tok, self.K, self.max_len, self.max_text, self.dev = rows, tok, K, max_len, max_text, dev

    def make(self, items):
        texts = [r["text_norm"] or r["text"] for r in items]
        enc = self.tok(texts, max_length=self.max_text, truncation=True, padding=True, return_tensors="pt")
        L = max(min(len(r["tokens"]), self.max_len) for r in items) + 1
        PAD, BOS, EOS = self.K, self.K + 1, self.K + 2
        tin = torch.full((len(items), L, 3), PAD, dtype=torch.long)
        tgt = torch.full((len(items), L, 3), PAD, dtype=torch.long)
        for b, r in enumerate(items):
            t = torch.tensor(r["tokens"][: self.max_len], dtype=torch.long).reshape(-1, 3)
            n = len(t)
            tin[b, 0] = BOS
            tin[b, 1:n + 1] = t
            tgt[b, :n] = t
            tgt[b, n] = EOS
        signer = torch.tensor([int(r.get("signer", 0)) for r in items], dtype=torch.long)
        d = self.dev
        return enc["input_ids"].to(d), enc["attention_mask"].to(d), tin.to(d), tgt.to(d), signer.to(d)


def epoch_batches(rows, bs, rng):
    return length_buckets([len(r["tokens"]) for r in rows], bs, rng)


@torch.no_grad()
def dev_loss(model, batcher, rows, c, dev, bs=32):
    model.eval()
    tot, accs, n = 0.0, np.zeros(3), 0
    for i in range(0, len(rows), bs):
        ids, att, tin, tgt, sig = batcher.make(rows[i:i + bs])
        with autocast(dev):
            logits = model(ids, att, tin, sig, body_now=tgt[..., 1])
        loss, acc = t2t_loss(logits, tgt, c)
        tot += loss.item()
        accs += acc
        n += 1
    model.train()
    return tot / max(1, n), accs / max(1, n)


@torch.no_grad()
def dev_generate(model, batcher, rows, vq, std, gt_store, bt, bt_tok, dev, c, beam=1):
    model.eval()
    hands = HAND_R + HAND_L
    poses, mje, mje_h, len_ratio = [], [], [], []
    for i in range(0, len(rows), 16):
        chunk = rows[i:i + 16]
        ids, att, _, _, sig = batcher.make(chunk)
        with autocast(dev):
            toks = model.generate(ids, att, sig, beam=beam)
        for r, t in zip(chunk, toks):
            xyz = tokens_to_pose(vq, std, t.cpu().numpy(), dev)
            gxyz, gmask = gt_store.get(gt_store.by_id[r["id"]])
            mje.append(dtw_mje(xyz, gxyz, gmask))
            mje_h.append(dtw_mje(xyz, gxyz, gmask, hands))
            len_ratio.append(len(t) / max(1, len(r["tokens"])))
            poses.append(xyz)
    out = {"dtw_mje": float(np.mean(mje)), "dtw_mje_hands": float(np.mean(mje_h)), "len_ratio": float(np.mean(len_ratio))}
    if bt is not None:
        hyps = backtranslate(bt, bt_tok, std, poses, dev)
        out.update(text_metrics(hyps, [r["text_norm"] or r["text"] for r in rows]))
        out["examples"] = list(zip([r["text"] for r in rows[:3]], hyps[:3]))
    model.train()
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    c = cfg["t2t"]
    set_seed(cfg.get("seed", 42))
    wd = work_dir(cfg)
    out = wd / "t2t"
    log = Logger(out, cfg)
    dev = device()
    rng = np.random.default_rng(cfg.get("seed", 42))

    seg = read_jsonl(wd / "tokens" / "segments.jsonl")
    train = [r for r in seg if r["split"] == "train" and r["tokens"]]
    dev_rows = [r for r in seg if r["split"] == "dev" and r["tokens"]]
    mpath = wd / "tokens" / "mnsl.jsonl"
    mnsl = [r for r in read_jsonl(mpath) if r["tokens"]] if mpath.exists() and c.get("use_mnsl", True) else []
    if c.get("only_verified"):
        verified = {r["id"] for r in Store(wd / "segments").rows if r.get("verified", True)}
        train = [r for r in train if r["id"] in verified]
    log.info(f"train {len(train)}, dev {len(dev_rows)}, mnsl {len(mnsl)}")
    n_signers = len(load_signers(wd))

    tok = load_tokenizer(c["text_model"])
    K = c.get("K", 512)
    model = Text2Token(**model_kwargs(c, n_signers, len(tok) if c["text_model"] == "tiny" else None)).to(dev)
    n_tr = sum(p.numel() for p in model.dec.parameters())
    log.info(f"Код тайлагч {n_tr / 1e6:.1f} сая, текст кодлогч {sum(p.numel() for p in model.text.parameters()) / 1e6:.0f} сая параметр")
    batcher = Batcher(train, tok, K, c.get("max_len", 160), c.get("max_text", 64), dev)

    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    gt_store = Store(wd / "segments")
    bt, bt_tok = load_backtrans(wd, dev)
    if bt is None:
        log.info("Буцаах орчуулгын загвар алга (work/backtrans/best.pt): загварыг dev DTW-MJE-ээр сонгоно")
    rng_dev = np.random.default_rng(0)
    dev_gen = [dev_rows[i] for i in sorted(rng_dev.choice(len(dev_rows), min(len(dev_rows), c.get("dev_gen_n", 100)), replace=False))] if dev_rows else []

    dict_steps = c.get("dict_steps", 4000) if mnsl else 0
    news_steps = c.get("steps", 60000)
    total = dict_steps + news_steps
    opt = torch.optim.AdamW([p for p in model.dec.parameters()], lr=c.get("lr", 3e-4), weight_decay=c.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(c.get("warmup", 2000), total))
    bs = c.get("batch", 32)
    steps_per_epoch = max(1, len(train) // bs)
    unfreeze_at = dict_steps + c.get("freeze_epochs", 5) * steps_per_epoch
    start, best, unfrozen = 0, None, False
    metric = "dtw_mje"

    def unfreeze():
        params = model.text.unfreeze_top(c.get("unfreeze_layers", 4))
        opt.add_param_group({"params": params, "lr": c.get("encoder_lr", 1e-5), "initial_lr": c.get("encoder_lr", 1e-5)})
        sched.base_lrs.append(c.get("encoder_lr", 1e-5))
        sched.lr_lambdas.append(sched.lr_lambdas[0])
        log.info(f"Кодлогчийн дээд {c.get('unfreeze_layers', 4)} давхаргыг сургаж эхэллээ ({sum(p.numel() for p in params) / 1e6:.1f} сая)")

    if args.resume and (out / "last.pt").exists():
        ck = load_ckpt(out / "last.pt")
        if ck.get("unfrozen"):
            unfreeze()
            unfrozen = True
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck.get("best")
        log.info(f"{start}-р алхмаас үргэлжлүүлнэ")

    model.train()
    queue, mqueue = [], []
    run = {"loss": 0.0, "acc_h": 0.0, "n": 0}
    for step in range(start, total):
        stage = "dict" if step < dict_steps else "news"
        if stage == "news" and not unfrozen and step >= unfreeze_at:
            unfreeze()
            unfrozen = True
        if stage == "dict":
            if not mqueue:
                mqueue = [list(b) for b in epoch_batches(mnsl, bs, rng)]
            items = [mnsl[i] for i in mqueue.pop()]
        else:
            if not queue:
                queue = [list(b) for b in epoch_batches(train, bs, rng)]
            items = [train[i] for i in queue.pop()]
            if mnsl:
                n_mix = int(rng.binomial(len(items), c.get("dict_mix", 0.1)))
                for j in range(n_mix):
                    items[j] = mnsl[int(rng.integers(len(mnsl)))]
        ids, att, tin, tgt, sig = batcher.make(items)
        body_now = corrupt(tgt[..., 1], K, c.get("token_noise", 0.1))
        tin = corrupt(tin, K, c.get("token_noise", 0.1))
        with autocast(dev):
            logits = model(ids, att, tin, sig, body_now=body_now)
        loss, acc = t2t_loss(logits, tgt, c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        run["loss"] += loss.item()
        run["acc_h"] += acc[0]
        run["n"] += 1
        if (step + 1) % c.get("log_every", 100) == 0:
            n = run.pop("n")
            log.log(step + 1, stage=stage, **{k: v / n for k, v in run.items()}, lr=sched.get_last_lr()[0])
            run = {"loss": 0.0, "acc_h": 0.0, "n": 0}
        if dev_rows and ((step + 1) % c.get("eval_every", 1000) == 0 or step + 1 == total):
            dl, da = dev_loss(model, batcher, dev_rows, c, dev)
            log.log(step + 1, dev_loss=dl, dev_acc_hands=float(da[0]), dev_acc_body=float(da[1]), dev_acc_face=float(da[2]))
        if dev_gen and ((step + 1) % c.get("gen_every", 5000) == 0 or step + 1 == total):
            ev = dev_generate(model, batcher, dev_gen, vq, std, gt_store, bt, bt_tok, dev, c)
            ex = ev.pop("examples", [])
            log.log(step + 1, **{"dev_" + k: v for k, v in ev.items()})
            for ref, hyp in ex:
                log.info(f"    эх: {ref}\n    буцаах орчуулга: {hyp}")
            score = ev[metric]
            better = best is None or (score > best if metric == "chrF" else score < best)
            state = dict(model=model.state_dict(), cfg=model_kwargs(c, n_signers, len(tok) if c["text_model"] == "tiny" else None),
                         step=step + 1, metric=metric, unfrozen=unfrozen)
            if better:
                best = score
                save_ckpt(out / "best.pt", **state, best=best)
                log.info(f"  ✔ шинэ хамгийн сайн загвар: {metric}={score:.4f}")
            save_ckpt(out / "last.pt", **state, best=best, opt=opt.state_dict(), sched=sched.state_dict())
    if not dev_gen:
        save_ckpt(out / "best.pt", model=model.state_dict(),
                  cfg=model_kwargs(c, n_signers, len(tok) if c["text_model"] == "tiny" else None), step=total)
    log.info(f"Дууслаа. Хамгийн сайн {metric}: {best}")


if __name__ == "__main__":
    main()
# [run2 patch]
