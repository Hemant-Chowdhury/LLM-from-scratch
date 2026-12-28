import torch
from torch import nn
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from LayerNorm import LayerNorm
from config import GPT2_SMALL_TRAIN_CONFIG

class TransformerBlock(nn.Module):
    def __init__(self, cnf):
        super().__init__()
        self.attn = MultiHeadAttention(cnf.emb_dim, cnf.emb_dim, cnf.context_length, cnf.drop_rate, cnf.n_heads, qkv_bias=cnf.qkv_bias)
        self.layerNorm1 = LayerNorm(cnf.emb_dim)
        self.layerNorm2 = LayerNorm(cnf.emb_dim)
        self.ff = FeedForward(cnf)
        self.dropout = nn.Dropout(cnf.drop_rate)

    def forward(self, x):
        shortcut = x
        x = self.layerNorm1(x)
        x = self.attn(x)
        x = self.dropout(x)
        x = x + shortcut

        shortcut = x
        x = self.layerNorm2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = x + shortcut
        return x

# torch.manual_seed(123)
# x = torch.rand(2, 4, 768)
# block = TransformerBlock(GPT2_SMALL_TRAIN_CONFIG)
# output = block(x)

# print("Input shape:", x.shape)
# print("Output shape:", output.shape)