"""Сургалт ба үнэлгээнд хуваалцах туслах функцууд: загвар ачаалах, токеныг поз болгох, буцаах орчуулга."""
import json

import numpy as np
import torch

from data.process import OneEuro


def load_signers(wd):
    p = wd / "signers.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"<unk>": 0}


def tokens_to_pose(vq, std, tokens, dev, smooth=True, fps=25):
    """tokens (L,3) -> мөрөөр нормчилсон (4L,110,3) поз."""
    if len(tokens) == 0:
        return np.zeros((1, 110, 3), np.float32)
    idx = torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=dev)[None]
    x = vq.decode(idx)[0].float().cpu().numpy()
    xyz = std.inverse(x)
    if smooth:
        xyz = OneEuro(freq=fps)(xyz.reshape(len(xyz), -1)).reshape(xyz.shape)
    return xyz.astype(np.float32)


def standardized(std, xyz):
    return ((xyz.reshape(len(xyz), -1) - std.mean) / std.std).astype(np.float32)


def load_backtrans(wd, dev):
    p = wd / "backtrans" / "best.pt"
    if not p.exists():
        return None, None
    from models.backtrans import BackTranslator
    from models.text_encoder import load_tokenizer
    from utils import load_ckpt
    ck = load_ckpt(p)
    model = BackTranslator(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, load_tokenizer(ck["cfg"]["text_model"])


@torch.no_grad()
def backtranslate(bt, tok, std, poses, dev, batch=16, beams=4):
    """poses: мөрөөр нормчилсон (T,110,3) жагсаалт -> монгол текстүүд."""
    out = []
    for i in range(0, len(poses), batch):
        chunk = [standardized(std, p) for p in poses[i:i + batch]]
        T = max(len(c) for c in chunk)
        T += T % 2
        x = np.zeros((len(chunk), T, 330), np.float32)
        m = np.zeros((len(chunk), T), bool)
        for b, c in enumerate(chunk):
            x[b, :len(c)], m[b, :len(c)] = c, True
        out += bt.translate(torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev), tok, beams=beams)
    return out
