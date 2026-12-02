"""Текстээс дохионы токен үүсгэх трансформер (өгүүллийн VII бүлгийн 4-р хэсэг).

Алхам бүрт гар, бие, нүүрний 3 токеныг 3 гаралтын толгойгоор зэрэг таамаглана.
Тусгай токен: PAD=K, BOS=K+1, EOS=K+2.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text_encoder import TextEncoder

PART_W = (1.0, 0.5, 0.5)   # гар, бие, нүүр


class TokenDecoder(nn.Module):
    def __init__(self, K=512, d=512, layers=6, heads=8, ff=2048, dropout=0.1, text_dim=768, n_signers=1,
                 max_len=512, cond_hands=False):
        super().__init__()
        self.K = K
        self.cond_hands = bool(cond_hands)
        self.PAD, self.BOS, self.EOS = K, K + 1, K + 2
        V = K + 3
        self.emb = nn.ModuleList([nn.Embedding(V, d) for _ in range(3)])
        self.pos = nn.Embedding(max_len + 2, d)
        self.signer = nn.Embedding(max(1, n_signers), d)
        self.mem_proj = nn.Linear(text_dim, d)
        layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, V) for _ in range(3)])
        if self.cond_hands:                      # body token of the same step -> hand head
            self.body2hand = nn.Embedding(V, d)
        self.max_len = max_len
        self.drop = nn.Dropout(dropout)

    def embed(self, tok, signer):
        B, L, _ = tok.shape
        pos = torch.arange(L, device=tok.device).clamp(max=self.max_len + 1)
        x = sum(self.emb[k](tok[..., k]) for k in range(3)) + self.pos(pos)[None] + self.signer(signer)[:, None]
        return self.drop(x)

    def hand_logits(self, h, body):
        """h (...,d) decoder state, body (...) body token of the same step -> hand logits (...,V)."""
        return self.heads[0](h + self.body2hand(body))

    def forward(self, tok_in, memory, mem_pad, signer, body_now=None, return_h=False):
        """tok_in (B,L,3), memory (B,S,text_dim), mem_pad (B,S) True=padding -> 3 logits (B,L,V).
        body_now (B,L): body target of the same step (training, cond_hands only)."""
        L = tok_in.shape[1]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tok_in.device), 1)
        x = self.embed(tok_in, signer)
        mem = self.mem_proj(memory)
        tgt_pad = tok_in[..., 0] == self.PAD
        h = self.dec(x, mem, tgt_mask=causal, tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=mem_pad)
        h = self.norm(h)
        out = [head(h) for head in self.heads]
        if self.cond_hands and body_now is not None:
            out[0] = self.hand_logits(h, body_now)
        return (out, h) if return_h else out


class Text2Token(nn.Module):
    def __init__(self, text_model="google/mt5-base", K=512, d=512, layers=6, heads=8, ff=2048, dropout=0.1,
                 n_signers=1, max_len=512, grad_ckpt=True, vocab_size=None, cond_hands=False, **_):
        super().__init__()
        self.text = TextEncoder(text_model, grad_ckpt, vocab_size)
        self.dec = TokenDecoder(K, d, layers, heads, ff, dropout, self.text.dim, n_signers, max_len, cond_hands)
        self.K = K

    def encode_text(self, ids, att):
        return self.text(ids, att), att == 0

    def forward(self, ids, att, tok_in, signer, body_now=None):
        mem, pad = self.encode_text(ids, att)
        return self.dec(tok_in, mem.float() if mem.dtype != torch.float32 else mem, pad, signer, body_now)

    # ---------------- үүсгэлт ----------------
    @torch.no_grad()
    def generate(self, ids, att, signer, max_steps=None, beam=1, temperature=1.0):
        """Буцаах: токены жагсаалтын жагсаалт [(L,3) LongTensor] багц бүрт."""
        mem, pad = self.encode_text(ids, att)
        mem = mem.float()
        B = ids.shape[0]
        n_text = att.sum(1)
        if max_steps is None:
            max_steps = int(min(self.dec.max_len, max(8, 4 * int(n_text.max()))))
        if beam <= 1:
            return self._greedy(mem, pad, signer, max_steps, n_text)
        return [self._beam(mem[b:b + 1], pad[b:b + 1], signer[b:b + 1], min(max_steps, 4 * int(n_text[b]) + 8), beam)
                for b in range(B)]

    def _greedy(self, mem, pad, signer, max_steps, n_text):
        d = self.dec
        B = mem.shape[0]
        tok = torch.full((B, 1, 3), d.BOS, dtype=torch.long, device=mem.device)
        done = torch.zeros(B, dtype=torch.bool, device=mem.device)
        limit = (4 * n_text + 8).clamp(max=max_steps)
        lengths = torch.full((B,), max_steps, dtype=torch.long, device=mem.device)
        for t in range(max_steps):
            logits, h = d(tok, mem, pad, signer, return_h=True)
            nxt = [None, None, None]
            for k in ((1, 2, 0) if d.cond_hands else (0, 1, 2)):
                lg = (d.hand_logits(h[:, -1], nxt[1]) if (k == 0 and d.cond_hands) else logits[k][:, -1]).clone()
                lg[:, d.PAD] = -1e9
                lg[:, d.BOS] = -1e9
                if t == 0:
                    lg[:, d.EOS] = -1e9
                nxt[k] = lg.argmax(-1)
            nxt = torch.stack(nxt, -1)
            is_eos = (nxt[:, 0] == d.EOS) | (t + 1 >= limit)
            newly = is_eos & ~done
            lengths[newly] = t
            done |= is_eos
            nxt[done] = d.EOS
            tok = torch.cat([tok, nxt[:, None]], 1)
            if bool(done.all()):
                break
        out = []
        for b in range(B):
            seq = tok[b, 1:1 + int(lengths[b])]
            seq = seq[(seq < self.K).all(-1)]
            out.append(seq)
        return out

    def _beam(self, mem, pad, signer, max_steps, beam):
        d = self.dec
        dev = mem.device
        beams = [(0.0, torch.full((1, 3), d.BOS, dtype=torch.long, device=dev))]
        finished = []
        for t in range(max_steps):
            tok = torch.stack([b[1] for b in beams])
            n = len(beams)
            logits, hs = d(tok, mem.expand(n, -1, -1), pad.expand(n, -1), signer.expand(n), return_h=True)

            def lsm(lg):
                lg = lg.float().clone()
                lg[..., d.PAD] = -1e9
                lg[..., d.BOS] = -1e9
                if t == 0:
                    lg[..., d.EOS] = -1e9
                return F.log_softmax(lg, -1)

            lps = [lsm(logits[k][:, -1]) for k in range(3)]

            def hand_lp(i, body):
                if not d.cond_hands:
                    return lps[0][i]
                return lsm(d.hand_logits(hs[i, -1], torch.as_tensor(body, device=dev)))

            cand = []
            for i, (score, seq) in enumerate(beams):
                eos_lp = (hand_lp(i, d.EOS)[d.EOS] + lps[1][i, d.EOS] + lps[2][i, d.EOS]).item()
                cand.append((score + eos_lp, seq, True))
                tb, tf = lps[1][i, :self.K].topk(2), lps[2][i, :self.K].topk(2)
                for b_ in range(2):
                    th = hand_lp(i, tb.indices[b_])[:self.K].topk(2)
                    for a in range(2):
                        for c in range(2):
                            s = score + (th.values[a] + tb.values[b_] + tf.values[c]).item()
                            new = torch.stack([th.indices[a], tb.indices[b_], tf.indices[c]])
                            cand.append((s, torch.cat([seq, new[None]]), False))
            cand.sort(key=lambda x: -x[0])
            beams = []
            for s, seq, fin in cand:
                if fin:
                    L = len(seq) - 1
                    finished.append((s / max(1, L) ** 0.7, seq))
                else:
                    beams.append((s, seq))
                if len(beams) >= beam:
                    break
            if len(finished) >= beam:
                break
        if not finished:
            finished = [(s / max(1, len(seq) - 1) ** 0.7, seq) for s, seq in beams]
        best = max(finished, key=lambda x: x[0])[1]
        return best[1:]


def t2t_loss(logits, target, cfg):
    """3 хэсгийн жигнэсэн хөндлөн энтропи, шошгоны зөөлрүүлэлттэй. target (B,L,3), PAD-ийг тооцохгүй."""
    K = logits[0].shape[-1] - 3
    PAD = K
    total, accs = 0.0, []
    w = cfg.get("part_weights", PART_W)
    for k in range(3):
        lg = logits[k].float().reshape(-1, logits[k].shape[-1])
        tg = target[..., k].reshape(-1)
        total = total + w[k] * F.cross_entropy(lg, tg, ignore_index=PAD, label_smoothing=cfg.get("label_smoothing", 0.1))
        valid = tg != PAD
        accs.append(((lg.argmax(-1) == tg) & valid).sum().item() / max(1, valid.sum().item()))
    return total / sum(w), accs


def corrupt(tok_in, K, p, generator=None):
    """Оролтын токены p хувийг санамсаргүй кодоор солино (BOS, PAD, EOS хэвээр)."""
    if p <= 0:
        return tok_in
    noise = torch.rand(tok_in.shape, device=tok_in.device) < p
    noise &= tok_in < K
    rnd = torch.randint(0, K, tok_in.shape, device=tok_in.device)
    return torch.where(noise, rnd, tok_in)


def lr_lambda(warmup, total, floor=0.05):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))
    return f
# [run2 patch]
