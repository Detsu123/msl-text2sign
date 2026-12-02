"""Буцаах орчуулгын загвар: поз -> монгол текст (өгүүллийн VII бүлгийн 6-р хэсэг).

Позын дарааллыг 4 давхаргат трансформер кодлогчоор кодлоод, mT5-ийн код тайлагчаар текст үүсгэнэ.
Зөвхөн бодит позоор сургаж, үүсгэсэн позын утгыг үнэлэхэд ашиглана.
"""
import torch
import torch.nn as nn


class PoseEncoder(nn.Module):
    def __init__(self, d=512, layers=4, heads=8, ff=2048, dropout=0.1, out_dim=768, max_len=1024):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(330, d, 5, stride=2, padding=2), nn.GELU(),
                                  nn.Conv1d(d, d, 3, padding=1))
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out_dim)
        self.max_len = max_len

    def forward(self, x, frame_mask):
        """x (B,T,330), frame_mask (B,T) True=бодит кадр -> (B,T/2,out_dim), (B,T/2) attention mask."""
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        m = frame_mask[:, ::2][:, :h.shape[1]]
        L = h.shape[1]
        pos = torch.arange(L, device=x.device).clamp(max=self.max_len - 1)
        h = self.enc(h + self.pos(pos)[None], src_key_padding_mask=~m)
        return self.proj(self.norm(h)), m.long()


class BackTranslator(nn.Module):
    def __init__(self, text_model="google/mt5-base", d=512, layers=4, heads=8, ff=2048, dropout=0.1,
                 train_embeddings=False, vocab_size=None, **_):
        super().__init__()
        from transformers import MT5Config, MT5ForConditionalGeneration
        if text_model == "tiny":
            cfg = MT5Config(vocab_size=vocab_size or 250112, d_model=64, d_kv=16, d_ff=128, num_layers=2,
                            num_decoder_layers=2, num_heads=4, feed_forward_proj="gated-gelu",
                            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
            self.t5 = MT5ForConditionalGeneration(cfg)
        else:
            self.t5 = MT5ForConditionalGeneration.from_pretrained(text_model)
        # mT5-ийн кодлогч хэрэггүй: санах ой хэмнэхийн тулд блокуудыг хасна
        self.t5.encoder.block = nn.ModuleList()
        dim = self.t5.config.d_model
        self.pose = PoseEncoder(d, layers, heads, ff, dropout, dim)
        if not train_embeddings:
            for p in self.t5.shared.parameters():
                p.requires_grad = False
            if getattr(self.t5, "lm_head", None) is not None and self.t5.lm_head.weight is not self.t5.shared.weight:
                for p in self.t5.lm_head.parameters():
                    p.requires_grad = False

    def _enc(self, x, frame_mask):
        from transformers.modeling_outputs import BaseModelOutput
        h, m = self.pose(x, frame_mask)
        return BaseModelOutput(last_hidden_state=h), m

    def forward(self, x, frame_mask, labels):
        enc, m = self._enc(x, frame_mask)
        return self.t5(encoder_outputs=enc, attention_mask=m, labels=labels).loss

    @torch.no_grad()
    def translate(self, x, frame_mask, tokenizer, beams=4, max_new_tokens=64):
        enc, m = self._enc(x, frame_mask)
        out = self.t5.generate(encoder_outputs=enc, attention_mask=m, num_beams=beams, max_new_tokens=max_new_tokens)
        return tokenizer.batch_decode(out, skip_special_tokens=True)
