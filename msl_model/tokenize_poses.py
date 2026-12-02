"""АЛХАМ 3. Сургасан VQ-VAE-ээр бүх өгүүлбэр, толийн позыг токен болгох.

  python tokenize_poses.py --config configs/default.yaml
Үр дүн: work/tokens/segments.jsonl, work/tokens/mnsl.jsonl  (мөр бүр: id, split, text_norm, signer, tokens [[гар,бие,нүүр],...])
"""
import torch

from data.dataset import Standardizer
from data.store import Store
from models.vqvae import build_vqvae
from utils import base_parser, device, load_ckpt, load_config, work_dir, write_jsonl


def load_vq(wd, dev):
    ck = load_ckpt(wd / "vq" / "best.pt")
    model = build_vqvae(ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    (wd / "tokens").mkdir(exist_ok=True)
    for name in ("segments", "mnsl"):
        if not Store.exists(wd / name):
            continue
        st = Store(wd / name)
        rows = []
        for i, r in enumerate(st.rows):
            xyz, mask = st.get(i)
            x, _ = std(xyz, mask)
            with torch.no_grad():
                idx = vq.encode(torch.from_numpy(x)[None].to(dev))[0].cpu().tolist()
            rows.append({"id": r["id"], "split": r["split"], "text": r.get("text", ""), "text_norm": r.get("text_norm", ""),
                         "signer": r.get("signer", 0), "source": r.get("source", ""), "kind": r.get("kind", ""),
                         "frames": r["length"], "tokens": idx})
            if (i + 1) % 1000 == 0:
                print(f"  {name}: {i + 1}/{len(st)}", flush=True)
        write_jsonl(wd / "tokens" / f"{name}.jsonl", rows)
        L = [len(r["tokens"]) for r in rows]
        print(f"✔ {name}: {len(rows)} дараалал, токены дундаж урт {sum(L) / max(1, len(L)):.1f}, хамгийн их {max(L) if L else 0}")


if __name__ == "__main__":
    main()
