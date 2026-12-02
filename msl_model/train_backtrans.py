"""АЛХАМ 4. Буцаах орчуулгын загвар (поз -> текст) сургах. Зөвхөн бодит позоор.

  python train_backtrans.py --config configs/default.yaml
prepare.py-ийн дараа хэзээ ч ажиллуулж болно (VQ-VAE шаардлагагүй).
Үр дүн: work/backtrans/best.pt (dev chrF). Бодит позын dev chrF нь бусад загварын "дээд хязгаар".
"""
import numpy as np
import torch

from data.dataset import Standardizer, augment, length_buckets
from data.store import Store
from eval.metrics import text_metrics
from models.backtrans import BackTranslator
from models.t2t import lr_lambda
from models.text_encoder import load_tokenizer
from utils import Logger, autocast, base_parser, device, load_ckpt, load_config, save_ckpt, set_seed, work_dir


def model_kwargs(c, vocab=None):
    kw = {k: c[k] for k in ("text_model", "d", "layers", "heads", "ff", "dropout", "train_embeddings") if k in c}
    if vocab:
        kw["vocab_size"] = vocab
    return kw


def make_batch(store, idxs, std, tok, dev, max_frames, max_text, aug=None, rng=None):
    xs = []
    for i in idxs:
        xyz, mask = store.get(i)
        if aug is not None:
            xyz, mask = augment(xyz, mask, rng, aug)
        x, _ = std(xyz[:max_frames], mask[:max_frames])
        xs.append(x)
    T = max(len(x) for x in xs)
    T += T % 2
    X = np.zeros((len(xs), T, 330), np.float32)
    M = np.zeros((len(xs), T), bool)
    for b, x in enumerate(xs):
        X[b, :len(x)], M[b, :len(x)] = x, True
    texts = [store.rows[i]["text_norm"] or store.rows[i]["text"] for i in idxs]
    lab = tok(texts, max_length=max_text, truncation=True, padding=True, return_tensors="pt")["input_ids"]
    lab[lab == tok.pad_token_id] = -100
    return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev), lab.to(dev), texts


@torch.no_grad()
def evaluate(model, store, idxs, std, tok, dev, c, beams=4):
    model.eval()
    hyps, refs = [], []
    for i in range(0, len(idxs), 16):
        x, m, _, texts = make_batch(store, idxs[i:i + 16], std, tok, dev, c.get("max_frames", 500), c.get("max_text", 64))
        with autocast(dev):
            hyps += model.translate(x, m, tok, beams=beams)
        refs += texts
    model.train()
    return text_metrics(hyps, refs), list(zip(refs[:3], hyps[:3]))


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    c = cfg["backtrans"]
    set_seed(cfg.get("seed", 42))
    wd = work_dir(cfg)
    out = wd / "backtrans"
    log = Logger(out, cfg)
    dev = device()
    rng = np.random.default_rng(cfg.get("seed", 42))
    std = Standardizer(wd / "stats.npz")
    store = Store(wd / "segments").to_memory()
    train = [i for i, r in enumerate(store.rows) if r["split"] == "train"
             and (r.get("verified", True) or not c.get("only_verified"))]  # true: текст нь засаагүй өгүүлбэрийг хасна
    dv = [i for i, r in enumerate(store.rows) if r["split"] == "dev"]
    dv_eval = sorted(np.random.default_rng(0).choice(dv, min(len(dv), c.get("dev_n", 300)), replace=False).tolist()) if dv else []
    tok = load_tokenizer(c["text_model"])
    vocab = len(tok) if c["text_model"] == "tiny" else None
    model = BackTranslator(**model_kwargs(c, vocab)).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    log.info(f"Сургагдах параметр: {sum(p.numel() for p in params) / 1e6:.1f} сая")
    pose_params = list(model.pose.parameters())
    pose_ids = {id(p) for p in pose_params}
    t5_params = [p for p in params if id(p) not in pose_ids]
    opt = torch.optim.AdamW([{"params": pose_params, "lr": c.get("lr", 1e-4)},
                             {"params": t5_params, "lr": c.get("t5_lr", 5e-5)}], weight_decay=c.get("weight_decay", 0.01))
    steps = c.get("steps", 30000)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(c.get("warmup", 1000), steps))
    start, best = 0, None
    if args.resume and (out / "last.pt").exists():
        ck = load_ckpt(out / "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck.get("best")
    aug = cfg.get("augment", {})
    lens = [store.rows[i]["length"] for i in train]
    bs = c.get("batch", 16)
    queue, run = [], {"loss": 0.0, "n": 0}
    model.train()
    for step in range(start, steps):
        if not queue:
            queue = [list(b) for b in length_buckets(lens, bs, rng)]
        idxs = [train[k] for k in queue.pop()]
        x, m, lab, _ = make_batch(store, idxs, std, tok, dev, c.get("max_frames", 500), c.get("max_text", 64), aug, rng)
        with autocast(dev):
            loss = model(x, m, lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run["loss"] += loss.item()
        run["n"] += 1
        if (step + 1) % c.get("log_every", 100) == 0:
            n = run.pop("n")
            log.log(step + 1, loss=run["loss"] / n, lr=sched.get_last_lr()[0])
            run = {"loss": 0.0, "n": 0}
        if dv_eval and ((step + 1) % c.get("eval_every", 2000) == 0 or step + 1 == steps):
            ev, ex = evaluate(model, store, dv_eval, std, tok, dev, c)
            log.log(step + 1, **{"dev_" + k: v for k, v in ev.items()})
            for ref, hyp in ex:
                log.info(f"    эх: {ref}\n    гарсан: {hyp}")
            state = dict(model=model.state_dict(), cfg=model_kwargs(c, vocab), step=step + 1)
            if best is None or ev["chrF"] > best:
                best = ev["chrF"]
                save_ckpt(out / "best.pt", **state, best=best)
                log.info(f"  ✔ шинэ хамгийн сайн загвар: chrF={best:.2f}")
            save_ckpt(out / "last.pt", **state, best=best, opt=opt.state_dict(), sched=sched.state_dict())
    log.info(f"Дууслаа. Бодит позын dev chrF (дээд хязгаар): {best}")


if __name__ == "__main__":
    main()
