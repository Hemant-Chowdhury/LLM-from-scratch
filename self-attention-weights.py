import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89], # Your (x^1)
     [0.55, 0.87, 0.66], # journey (x^2)
     [0.57, 0.85, 0.64], # starts  (x^3)
     [0.22, 0.58, 0.33], # with   (x^4)
     [0.77, 0.25, 0.10], # one   (x^5) 
     [0.05, 0.80, 0.55]] # step (x^6)
)


d_in = inputs.shape[1] # 3 is the input dimension
d_out = 2

torch.manual_seed(123)
w_query = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
w_key = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
w_value = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)

query = inputs @ w_query # (6, 2)
keys = inputs @ w_key # (6, 2)

scores = query @ keys.T # (6, 6)
print("Scores:\n", scores)
d_k = keys.shape[1] # 2

attn_weights = torch.softmax(scores / (d_k ** 0.5), dim=-1) # (6, 6) , reason for scaled-dot product attention is to prevent the dot products from growing too large in magnitude, which can lead to small gradients and slow learning. By scaling the dot products by the square root of the dimension of the key vectors (d_k), we ensure that the softmax function operates in a more stable range, leading to better gradient flow during training.
values = inputs @ w_value # (6, 2)
context_vec = attn_weights @ values # (6, 2)

print("Context Vector:\n", context_vec)

k = torch.nn