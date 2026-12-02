"""Хэсэгчилсэн VQ-VAE (өгүүллийн VII бүлгийн 3-р хэсэг).

Гар, бие, нүүр тус бүр өөрийн кодлогч, кодын толь (K=512, EMA), код тайлагчтай.
4 кадр -> 1 токен (2 удаа алхам 2-оор шахна).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.keypoints import PART_NAMES, PARTS


def part_columns(part):
    return torch.tensor([3 * p + k for p in PARTS[part] for k in range(3)], dtype=torch.long)


class ResBlock(nn.Module):
    def __init__(self, ch, dilation=1, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.GELU(), nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
                                 nn.GELU(), nn.Dropout(dropout), nn.Conv1d(ch, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, in_dim, hidden, code_dim, n_down=2, res_per_level=2, dropout=0.1):
        super().__init__()
        layers = [nn.Conv1d(in_dim, hidden, 3, padding=1)]
        for _ in range(n_down):
            layers += [nn.Conv1d(hidden, hidden, 4, stride=2, padding=1)]
            layers += [ResBlock(hidden, 3 ** d, dropout) for d in range(res_per_level)]
        layers += [nn.GELU(), nn.Conv1d(hidden, code_dim, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):          # (B, D, T) -> (B, C, T/4)
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_dim, hidden, code_dim, n_up=2, res_per_level=2, dropout=0.1):
        super().__init__()
        layers = [nn.Conv1d(code_dim, hidden, 3, padding=1)]
        for _ in range(n_up):
            layers += [ResBlock(hidden, 3 ** d, dropout) for d in reversed(range(res_per_level))]
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(hidden, hidden, 3, padding=1)]
        layers += [nn.GELU(), nn.Conv1d(hidden, out_dim, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class EMAQuantizer(nn.Module):
    def __init__(self, K=512, dim=512, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.dim, self.decay, self.eps = K, dim, decay, eps
        self.register_buffer("embed", torch.randn(K, dim) * 0.1)
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("embed_sum", self.embed.clone())
        self.register_buffer("usage", torch.zeros(K))       # сүүлийн reset-ээс хойших хэрэглээ
        self.register_buffer("inited", torch.tensor(False))
        self.last_z = None

    @torch.no_grad()
    def _init(self, z):
        idx = torch.randperm(len(z), device=z.device)[: self.K]
        if len(idx) < self.K:
            idx = idx.repeat(self.K // len(idx) + 1)[: self.K]
        self.embed.copy_(z[idx])
        self.embed_sum.copy_(z[idx])
        self.cluster_size.fill_(1.0)
        self.inited.fill_(True)

    def codes(self, z):            # z (N, C)
        d = (z.pow(2).sum(1, keepdim=True) - 2 * z @ self.embed.t() + self.embed.pow(2).sum(1)[None])
        return d.argmin(1)

    def forward(self, z):          # z (B, C, L)
        B, C, L = z.shape
        flat = z.permute(0, 2, 1).reshape(-1, C).float()
        if self.training and not bool(self.inited):
            self._init(flat)
        idx = self.codes(flat)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type(flat.dtype)
                n = onehot.sum(0)
                self.cluster_size.mul_(self.decay).add_(n, alpha=1 - self.decay)
                self.embed_sum.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                total = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (total + self.K * self.eps) * total
                self.embed.copy_(self.embed_sum / size[:, None])
                self.usage.add_(n)
                self.last_z = flat.detach()
        commit = F.mse_loss(flat, q.detach())
        q = flat + (q - flat).detach()          # straight-through
        probs = torch.bincount(idx, minlength=self.K).float() / max(1, len(idx))
        ppl = torch.exp(-(probs * torch.log(probs + 1e-10)).sum())
        return q.reshape(B, L, C).permute(0, 2, 1), idx.reshape(B, L), commit, ppl

    @torch.no_grad()
    def reset_dead(self, threshold=1e-3):
        """Ашиглагдаагүй кодыг сүүлийн багцын санамсаргүй вектороор дахин эхлүүлнэ."""
        if self.last_z is None:
            return 0
        dead = (self.usage < 1) | (self.cluster_size < threshold)
        n = int(dead.sum())
        if n:
            z = self.last_z
            pick = z[torch.randint(0, len(z), (n,), device=z.device)]
            self.embed[dead] = pick
            self.embed_sum[dead] = pick
            self.cluster_size[dead] = 1.0
        self.usage.zero_()
        return n

    def lookup(self, idx):
        return self.embed[idx]


class PartVQ(nn.Module):
    def __init__(self, part, hidden=512, code_dim=512, K=512, res_per_level=2, dropout=0.1, decay=0.99):
        super().__init__()
        self.part = part
        dim = len(PARTS[part]) * 3
        self.register_buffer("cols", part_columns(part), persistent=False)
        self.enc = Encoder(dim, hidden, code_dim, 2, res_per_level, dropout)
        self.quant = EMAQuantizer(K, code_dim, decay)
        self.dec = Decoder(dim, hidden, code_dim, 2, res_per_level, dropout)


class PartwiseVQVAE(nn.Module):
    """x (B,T,330) -> сэргээлт (B,T,330), токен (B, T/4, 3) [hands, body, face]."""
    down = 4

    def __init__(self, hidden=512, code_dim=512, K=512, res_per_level=2, dropout=0.1, decay=0.99, **_):
        super().__init__()
        self.K = K
        self.parts = nn.ModuleDict({p: PartVQ(p, hidden, code_dim, K, res_per_level, dropout, decay)
                                    for p in PART_NAMES})

    def _pad(self, x):
        T = x.shape[1]
        pad = (-T) % self.down
        if pad:
            x = F.pad(x, (0, 0, 0, pad), mode="replicate" if T > 1 else "constant")
        return x, T

    def forward(self, x):
        x, T = self._pad(x)
        out = torch.zeros_like(x)
        idxs, commits, ppls = [], {}, {}
        for name in PART_NAMES:
            p = self.parts[name]
            xi = x[..., p.cols].transpose(1, 2)
            z = p.enc(xi)
            q, idx, commit, ppl = p.quant(z)
            rec = p.dec(q).transpose(1, 2)
            out[..., p.cols] = rec.to(out.dtype)
            idxs.append(idx)
            commits[name], ppls[name] = commit, ppl
        return out[:, :T], torch.stack(idxs, -1), commits, ppls

    @torch.no_grad()
    def encode(self, x):
        x, T = self._pad(x)
        res = []
        for name in PART_NAMES:
            p = self.parts[name]
            z = p.enc(x[..., p.cols].transpose(1, 2))
            B, C, L = z.shape
            res.append(p.quant.codes(z.permute(0, 2, 1).reshape(-1, C).float()).reshape(B, L))
        return torch.stack(res, -1)          # (B, L, 3)

    @torch.no_grad()
    def decode(self, idx):
        """idx (B, L, 3) -> (B, 4L, 330)."""
        B, L, _ = idx.shape
        out = None
        for k, name in enumerate(PART_NAMES):
            p = self.parts[name]
            q = p.quant.lookup(idx[..., k].clamp(0, self.K - 1)).permute(0, 2, 1)
            rec = p.dec(q).transpose(1, 2)
            if out is None:
                out = torch.zeros(B, rec.shape[1], 330, device=rec.device, dtype=rec.dtype)
            out[..., p.cols] = rec
        return out

    def reset_dead(self):
        return {name: self.parts[name].quant.reset_dead() for name in PART_NAMES}


def vq_loss(rec, target, mask, commits, cfg):
    """L1 + λ_v·хурдны L1 + β·commitment. Гарын жин 2."""
    w = torch.ones(330, device=rec.device)
    hand_cols = part_columns("hands").to(rec.device)
    w[hand_cols] = cfg.get("hand_weight", 2.0)
    m = mask.float() * w
    denom = m.sum().clamp(min=1)
    rec_l = ((rec - target).abs() * m).sum() / denom
    vm = (mask[:, 1:] & mask[:, :-1]).float() * w
    vel = ((rec[:, 1:] - rec[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs()
    vel_l = (vel * vm).sum() / vm.sum().clamp(min=1)
    commit = sum(commits.values())
    loss = rec_l + cfg.get("lambda_vel", 0.5) * vel_l + cfg.get("beta", 0.25) * commit
    return loss, {"rec": rec_l.item(), "vel": vel_l.item(), "commit": float(commit)}


def build_vqvae(cfg):
    return PartwiseVQVAE(**cfg)
