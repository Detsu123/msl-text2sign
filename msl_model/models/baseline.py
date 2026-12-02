"""Суурь загвар: глоссгүй Progressive Transformer (Saunders нар, 2020).

Ижил mT5 кодлогчтой; код тайлагч кадр бүрийн 330 координат ба "явцын тоолуур"-ыг
(0 -> 1) L1/MSE алдагдлаар шууд таамаглана. frame_stride=2 бол 12.5 кадр/сек дээр ажиллана.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .text_encoder import TextEncoder


class ProgressiveTransformer(nn.Module):
    def __init__(self, text_model="google/mt5-base", d=512, layers=6, heads=8, ff=2048, dropout=0.1,
                 n_signers=1, max_frames=600, grad_ckpt=True, vocab_size=None, **_):
        super().__init__()
        self.text = TextEncoder(text_model, grad_ckpt, vocab_size)
        self.inp = nn.Linear(331, d)
        self.pos = nn.Embedding(max_frames + 2, d)
        self.signer = nn.Embedding(max(1, n_signers), d)
        self.mem_proj = nn.Linear(self.text.dim, d)
        layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 331)
        self.max_frames = max_frames

    def _decode(self, frames_in, mem, mem_pad, signer, tgt_pad=None):
        L = frames_in.shape[1]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=frames_in.device), 1)
        pos = torch.arange(L, device=frames_in.device).clamp(max=self.max_frames + 1)
        x = self.inp(frames_in) + self.pos(pos)[None] + self.signer(signer)[:, None]
        h = self.dec(x, self.mem_proj(mem), tgt_mask=causal, tgt_key_padding_mask=tgt_pad,
                     memory_key_padding_mask=mem_pad)
        return self.out(self.norm(h))

    def forward(self, ids, att, frames_in, signer, tgt_pad=None):
        mem = self.text(ids, att).float()
        return self._decode(frames_in, mem, att == 0, signer, tgt_pad)

    @torch.no_grad()
    def generate(self, ids, att, signer, max_frames=None):
        mem = self.text(ids, att).float()
        pad = att == 0
        B = ids.shape[0]
        max_frames = max_frames or self.max_frames
        cur = torch.zeros(B, 1, 331, device=ids.device)          # эхлэл: 0 поз, тоолуур 0
        lengths = torch.full((B,), max_frames, dtype=torch.long, device=ids.device)
        done = torch.zeros(B, dtype=torch.bool, device=ids.device)
        for t in range(max_frames):
            y = self._decode(cur, mem, pad, signer)[:, -1:]
            cnt = y[..., -1]
            fin = (cnt[:, 0] >= 0.98) & ~done & (t > 2)
            lengths[fin] = t + 1
            done |= fin
            cur = torch.cat([cur, y], 1)
            if bool(done.all()):
                break
        return [cur[b, 1:1 + int(lengths[b]), :330] for b in range(B)]


def pt_loss(pred, target, mask, counter):
    """pred (B,L,331), target (B,L,330), mask (B,L,330), counter (B,L)."""
    m = mask.float()
    l1 = ((pred[..., :330].float() - target).abs() * m).sum() / m.sum().clamp(min=1)
    valid = mask.any(-1).float()
    cnt = (((pred[..., 330].float() - counter) ** 2) * valid).sum() / valid.sum().clamp(min=1)
    return l1 + cnt, {"l1": l1.item(), "counter": cnt.item()}
