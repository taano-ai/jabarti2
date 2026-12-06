
import torch
import torch.nn as nn
from model.config import MyConfig


class MultiHeadAttention(nn.Module):

    def __init__(self, config: MyConfig):
        super().__init__()

        self.d_model = config.d_model
        self.max_seq_len = config.max_seq_len
        self.heads = config.n_heads

        assert self.d_model % self.heads == 0, \
            "d_model must be divisible by n_heads"

        self.d_k = self.d_model // self.heads

        self.Wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wo = nn.Linear(self.d_model, self.d_model)

        mask = torch.triu(
            torch.ones(self.max_seq_len, self.max_seq_len),
            diagonal=1
        ).bool()

        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x, use_cache=False, past=None):

        b, t, c = x.shape

        past_len = 0 if past is None else past[0].shape[2]
        total_len = past_len + t

        if total_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {total_len} exceeds max_seq_len "
                f"{self.max_seq_len}"
            )

        q = self.Wq(x).reshape(b, t, self.heads, self.d_k).transpose(1, 2)

        k = self.Wk(x).reshape(b, t, self.heads, self.d_k).transpose(1, 2)

        v = self.Wv(x).reshape(b, t, self.heads, self.d_k).transpose(1, 2)

        if past is not None:
            k_old, v_old = past
            k = torch.cat([k_old, k], dim=2)
            v = torch.cat([v_old, v], dim=2)

        new_cache = (k, v) if use_cache else None

        scores = q @ k.transpose(-2, -1) / (self.d_k ** 0.5)

        mask = self.mask[past_len:total_len, :total_len]
        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        out = weights @ v
        out = out.transpose(1, 2).reshape(b, t, c)
        out = self.Wo(out)

        return (out, new_cache) if use_cache else out, new_cache
