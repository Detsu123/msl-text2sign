"""mT5 текст кодлогч (урьдчилан сургасан). Туршилтад "tiny" загвар ашиглаж болно."""
import torch
import torch.nn as nn


def load_tokenizer(name):
    """mT5 токенчлогч. "tiny" үед MSL_TINY_TOKENIZER орчны хувьсагчийн замаас (туршилтад)."""
    import os
    from transformers import AutoTokenizer
    tok_name = os.environ.get("MSL_TINY_TOKENIZER", "google/mt5-base") if name == "tiny" else name
    return AutoTokenizer.from_pretrained(tok_name)


class TextEncoder(nn.Module):
    def __init__(self, name="google/mt5-base", grad_ckpt=True, vocab_size=None):
        super().__init__()
        from transformers import MT5Config, MT5EncoderModel
        if name == "tiny":   # зөвхөн кодыг шалгах жижиг санамсаргүй загвар
            cfg = MT5Config(vocab_size=vocab_size or 250112, d_model=64, d_kv=16, d_ff=128, num_layers=2,
                            num_heads=4, feed_forward_proj="gated-gelu")
            self.model = MT5EncoderModel(cfg)
        else:
            self.model = MT5EncoderModel.from_pretrained(name)
        self.dim = self.model.config.d_model
        self.n_layers = self.model.config.num_layers
        if grad_ckpt:
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.model.gradient_checkpointing_enable()
        self.freeze_all()

    def freeze_all(self):
        for p in self.model.parameters():
            p.requires_grad = False

    def unfreeze_top(self, n):
        """Дээд n давхарга ба эцсийн норм-ыг сургана (вектор дүрслэл хөлдөө хэвээр)."""
        self.freeze_all()
        blocks = self.model.encoder.block
        for b in blocks[max(0, len(blocks) - n):]:
            for p in b.parameters():
                p.requires_grad = True
        for p in self.model.encoder.final_layer_norm.parameters():
            p.requires_grad = True
        return [p for p in self.model.parameters() if p.requires_grad]

    def forward(self, input_ids, attention_mask):
        any_train = any(p.requires_grad for p in self.model.parameters())
        with torch.set_grad_enabled(any_train and self.training):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state
