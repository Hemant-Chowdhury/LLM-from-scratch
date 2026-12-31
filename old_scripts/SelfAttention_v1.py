import torch
import torch.nn as nn

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
        self.W_key = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
        self.W_value = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)

    def forward(self, inputs):
        query = inputs @ self.W_query
        keys = inputs @ self.W_key
        values = inputs @ self.W_value

        scores = query @ keys.T
        d_k = keys.shape[1]
        attn_weights = torch.softmax(scores / (d_k ** 0.5), dim=-1)
        context_vec = attn_weights @ values

        return context_vec, attn_weights


inputs = torch.tensor(
    [[0.43, 0.15, 0.89], # Your (x^1)
     [0.55, 0.87, 0.66], # journey (x^2)
     [0.57, 0.85, 0.64], # starts  (x^3)
     [0.22, 0.58, 0.33], # with   (x^4)
     [0.77, 0.25, 0.10], # one   (x^5) 
     [0.05, 0.80, 0.55]] # step (x^6)
)

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(3, 2)
print(sa_v1(inputs))