"""АЛХАМ 2. Хэсэгчилсэн VQ-VAE сургах (1-р үе шат).

  python train_vq.py --config configs/default.yaml
  python train_vq.py --config configs/default.yaml --resume          # тасалдсан сургалтыг үргэлжлүүлэх
  python train_vq.py --set vq.steps=2000                             # богино туршилт
Үр дүн: work/vq/best.pt, last.pt, log.txt, tb/ (TensorBoard)
"""
import numpy as np
import torch

from data.dataset import Standardizer, WindowSampler
from data.store import Store
from models.vqvae import build_vqvae, vq_loss
from utils import Logger, autocast, base_parser, device, load_ckpt, load_config, save_ckpt, set_seed, work_dir


def model_kwargs(c):
    return {k: c[k] for k in ("hidden", "code_dim", "K", "res_per_level", "dropout", "decay") if k in c}


@torch.no_grad()
def evaluate(model, sampler, std, dev, n_batches=20, batch=128):
    model.eval()
    tot = {"rec": 0.0, "mje": 0.0, "mje_hands": 0.0}
    ppl = {"hands": 0.0, "body": 0.0, "face": 0.0}
    from data.keypoints import HAND_L, HAND_R
    hands = np.array(HAND_R + HAND_L)
    for _ in range(n_batches):
        _, X, M = sampler.sample(batch)
        x = torch.from_numpy(X).to(dev)
        m = torch.from_numpy(M).to(dev)
        with autocast(dev):
            rec, idx, commits, ppls = model(x)
        rec = rec.float()
        tot["rec"] += (((rec - x).abs() * m).sum() / m.sum().clamp(min=1)).item()
        # мөрөөр нормчилсон координат дахь үений алдаа
        r = rec.cpu().numpy().reshape(-1, 330) * std.std + std.mean
        g = X.reshape(-1, 330) * std.std + std.mean
        mk = M.reshape(-1, 110, 3)[..., 0]
        d = np.linalg.norm((r - g).reshape(-1, 110, 3), axis=-1)
        tot["mje"] += float((d * mk).sum() / max(1, mk.sum()))
        tot["mje_hands"] += float((d[:, hands] * mk[:, hands]).sum() / max(1, mk[:, hands].sum()))
        # PPL-ийг бүх багцын кодоор
        for k, name in enumerate(("hands", "body", "face")):
            ids = idx[..., k].reshape(-1)
            p = torch.bincount(ids, minlength=model.K).float()
            p = p / p.sum()
            ppl[name] += float(torch.exp(-(p * torch.log(p + 1e-10)).sum()))
    model.train()
    out = {k: v / n_batches for k, v in tot.items()}
    out.update({f"ppl_{k}": v / n_batches for k, v in ppl.items()})
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    c = cfg["vq"]
    set_seed(cfg.get("seed", 42))
    wd = work_dir(cfg)
    out = wd / "vq"
    log = Logger(out, cfg)
    dev = device()
    log.info(f"Төхөөрөмж: {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}")

    std = Standardizer(wd / "stats.npz")
    seg = Store(wd / "segments").to_memory()
    sources_train, sources_dev = [], []
    tr = [i for i, r in enumerate(seg.rows) if r["split"] == "train"]
    dv = [i for i, r in enumerate(seg.rows) if r["split"] == "dev"]
    if Store.exists(wd / "full") and len(Store(wd / "full")):
        full = Store(wd / "full").to_memory()
        sources_train.append((full, list(range(len(full)))))
        log.info(f"Бүтэн нэвтрүүлэг: {len(full)} видео")
    else:
        sources_train.append((seg, tr))
        log.info(f"full.pose алга: сургалтын {len(tr)} өгүүлбэр дээр сургана")
    if Store.exists(wd / "mnsl") and c.get("use_mnsl", True):
        mn = Store(wd / "mnsl").to_memory()
        sources_train.append((mn, list(range(len(mn)))))
        log.info(f"mnsl.mn толь: {len(mn)} клип")
    sources_dev.append((seg, dv if dv else tr[:50]))
    aug = cfg.get("augment", {}) if c.get("augment", True) else None
    train_s = WindowSampler(sources_train, std, c.get("window", 64), aug, seed=cfg.get("seed", 42))
    dev_s = WindowSampler(sources_dev, std, c.get("window", 64), None, seed=123)
    log.info(f"Сургалтын кадр: {train_s.total_frames} ({train_s.total_frames / 25 / 3600:.1f} цаг)")

    model = build_vqvae(model_kwargs(c)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    log.info(f"VQ-VAE параметр: {n_par / 1e6:.1f} сая")
    opt = torch.optim.AdamW(model.parameters(), lr=c.get("lr", 2e-4), weight_decay=c.get("weight_decay", 0.01))
    steps = c.get("steps", 100000)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / c.get("warmup", 1000)) *
                                              (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps)))))
    start, best = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        ck = load_ckpt(out / "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck.get("best", best)
        log.info(f"{start}-р алхмаас үргэлжлүүлнэ")

    model.train()
    bs = c.get("batch", 256)
    run = {}
    for step in range(start, steps):
        Xin, X, M = train_s.sample(bs)
        xin = torch.from_numpy(Xin).to(dev, non_blocking=True)
        x = torch.from_numpy(X).to(dev, non_blocking=True)
        m = torch.from_numpy(M).to(dev, non_blocking=True)
        with autocast(dev):
            rec, idx, commits, ppls = model(xin)
        loss, parts = vq_loss(rec.float(), x, m, commits, c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + v
        for k, v in ppls.items():
            run["ppl_" + k] = run.get("ppl_" + k, 0.0) + float(v)
        if (step + 1) % c.get("reset_every", 100) == 0:
            reset = model.reset_dead()
            run["reset"] = run.get("reset", 0) + sum(reset.values())
        if (step + 1) % c.get("log_every", 100) == 0:
            n = c.get("log_every", 100)
            log.log(step + 1, loss=float(loss), lr=sched.get_last_lr()[0],
                    **{k: (v / n if not k.startswith("reset") else int(v)) for k, v in run.items()})
            run = {}
        if (step + 1) % c.get("eval_every", 2000) == 0 or step + 1 == steps:
            ev = evaluate(model, dev_s, std, dev)
            log.log(step + 1, **{"dev_" + k: v for k, v in ev.items()})
            state = dict(model=model.state_dict(), cfg=model_kwargs(c), step=step + 1, best=best)
            if ev["rec"] < best:
                best = ev["rec"]
                state["best"] = best
                save_ckpt(out / "best.pt", **state)
                log.info(f"  ✔ шинэ хамгийн сайн загвар (dev rec {best:.4f}, MJE {ev['mje']:.4f})")
            save_ckpt(out / "last.pt", **state, opt=opt.state_dict(), sched=sched.state_dict())
    log.info(f"Дууслаа. Хамгийн сайн dev rec: {best:.4f}. Дараагийн алхам: python tokenize_poses.py")


if __name__ == "__main__":
    main()
