import torch
from torch import nn
from GELU import GELU


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim), # Expansion
            GELU(), # Non linear activation function, so that the linear layers are disconnected
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim), # Contraction
        )

    def forward(self, x): 
        return self.layers(x)




# from config import GPT2_SMALL_TRAIN_CONFIG


# ffn = FeedForward(GPT2_SMALL_TRAIN_CONFIG)
# x = torch.rand(2,3,768)
# out = ffn(x)
# print(out.shape)