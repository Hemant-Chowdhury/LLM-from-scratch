import torch
import torch.nn.functional as F

# tensor3d = torch.tensor([[1, 2, 3], [4, 5, 6]])
# print(tensor3d)
# print(tensor3d.shape)
# print(tensor3d.view(3, 2))
# print(tensor3d.T)
# print(tensor3d @ tensor3d.T)

y = torch.tensor([1.0])
x1 = torch.tensor([1.1])
w1 = torch.tensor([2.2])
b = torch.tensor([0.0])
z = x1 * w1 + b
a = torch.sigmoid(z)
loss = F.binary_cross_entropy(a, y)