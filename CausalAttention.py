import torch
import torch.nn as nn

class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, inputs): # input includes batch dimension, shape: (b, num_tokens, d_in)
        b, num_tokens, d_in = inputs.shape
        queries = self.W_query(inputs) # (b, num_tokens, d_out)
        keys = self.W_key(inputs) # (b, num_tokens, d_out)
        values = self.W_value(inputs) # (b, num_tokens, d_out)

        attn_scores = queries @ keys.transpose(1,2) # (b, num_tokens, num_tokens)
        attn_scores.masked_fill_(self.causal_mask[:num_tokens, :num_tokens].bool(), -torch.inf)
        d_k = keys.shape[-1]
        attn_weights = torch.softmax(attn_scores/ (d_k ** 0.5), dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values # (b, num_tokens, d_out)

        return context_vec


inputs = torch.tensor(
    [[0.43, 0.15, 0.89], # Your (x^1)
     [0.55, 0.87, 0.66], # journey (x^2)
     [0.57, 0.85, 0.64], # starts  (x^3)
     [0.22, 0.58, 0.33], # with   (x^4)
     [0.77, 0.25, 0.10], # one   (x^5) 
     [0.05, 0.80, 0.55]] # step (x^6)
)


batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)
print(batch)

torch.manual_seed(123)
context_length = batch.shape[1]
causal_attn = CausalAttention(3, 2, context_length, dropout=0.0)
print(causal_attn(batch))