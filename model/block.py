import torch
import torch.nn as nn
from model.config import MyConfig
from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, config: MyConfig):
        super().__init__()

        self.attn = MultiHeadAttention(config)
        self.ffn = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, use_cache=False, kv_cache=None):

        att_out, updated_cache  = self.attn(self.ln1(x), use_cache, kv_cache)

        x = x + self.dropout(att_out)

        ff_out = self.ffn(self.ln2(x))
        x = x + self.dropout(ff_out)
        return x, updated_cache


