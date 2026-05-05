"""
Simple character-level embedding layer for offline mode.
Replaces BERT when network is unavailable (no HuggingFace access).
Uses learnable character embeddings + positional encoding + Transformer encoder.
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CharTransformerEncoder(nn.Module):
    """Character-level Transformer encoder for Chinese NER.

    Replaces BERT for offline operation. Uses:
    - Character embeddings (vocab_size ~5000 common Chinese chars + special tokens)
    - Sinusoidal positional encoding
    - Multi-layer Transformer encoder
    """

    def __init__(
        self,
        vocab_size: int = 6000,
        hidden_size: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        max_length: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": hidden_size})()

        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.pos_encoding = PositionalEncoding(hidden_size, max_length, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **kwargs):
        """Forward pass compatible with BERT interface.

        Returns object with last_hidden_state attribute.
        """
        # Support both positional and keyword input
        if input_ids is None and len(kwargs) > 0:
            input_ids = kwargs.get('input_ids', kwargs.get('x', None))
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)

        # Create src_key_padding_mask (True = ignore)
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        output = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Return BERT-compatible output
        return type("Output", (), {"last_hidden_state": output})()


class SimpleTokenizer:
    """Simple character-level tokenizer compatible with BERT interface.

    Maps Chinese characters and special tokens to IDs.
    """

    def __init__(self, max_length=128):
        self.max_length = max_length
        self.vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}
        self.id_to_token = {v: k for k, v in self.vocab.items()}

        # Add common Chinese characters and ASCII
        char_id = 4
        # ASCII printable chars
        for i in range(32, 127):
            c = chr(i)
            if c not in self.vocab:
                self.vocab[c] = char_id
                self.id_to_token[char_id] = c
                char_id += 1

        # Common Chinese characters used in medical domain
        common_chars = (
            "发烧咳嗽流鼻涕头痛腹泻呕吐鼻塞呼吸困难嗓子疼乏力食欲不振腹痛便秘皮疹"
            "布洛芬蒙脱石散妈咪爱蒲地蓝头孢阿莫西林小儿止咳糖浆双黄连美林思密达"
            "消炎药感冒药退烧药益生菌抗生素抗病毒中成药"
            "血常规检查尿便胸片超声肝功能血沉"
            "输液雾化接种灌肠穿刺手术"
            "孩子有没有之前建议可以做吃药打针点滴体温多少天了"
            "您好请问我需要什么情况症状严重怎么治疗医生患者"
            "支气管炎发热上呼吸道感染消化不良黄疸肺炎"
            "个多月年岁左右大今天昨天前天后"
        )
        for c in common_chars:
            if c not in self.vocab:
                self.vocab[c] = char_id
                self.id_to_token[char_id] = c
                char_id += 1

        self.vocab_size = char_id
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2

    def __call__(self, text, max_length=None, padding="max_length", truncation=True, return_tensors="pt"):
        max_length = max_length or self.max_length

        # Tokenize: character-level
        char_ids = [self.cls_token_id]
        for c in text:
            char_ids.append(self.vocab.get(c, 3))  # 3 = [UNK]
        char_ids.append(self.sep_token_id)

        if truncation and len(char_ids) > max_length:
            char_ids = char_ids[:max_length - 1] + [self.sep_token_id]

        seq_len = len(char_ids)
        if padding == "max_length":
            char_ids = char_ids + [0] * (max_length - seq_len)

        attention_mask = [1] * seq_len + [0] * (max_length - seq_len)
        token_type_ids = [0] * max_length

        if return_tensors == "pt":
            import torch
            return {
                "input_ids": torch.tensor([char_ids]),
                "attention_mask": torch.tensor([attention_mask]),
                "token_type_ids": torch.tensor([token_type_ids]),
            }
        return {
            "input_ids": [char_ids],
            "attention_mask": [attention_mask],
            "token_type_ids": [token_type_ids],
        }

    def convert_ids_to_tokens(self, ids):
        """Convert IDs back to tokens."""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return [self.id_to_token.get(i, "[UNK]") for i in ids]

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        """Compatible interface - ignores model_name."""
        return cls(**kwargs)
