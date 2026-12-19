
import torch

# 1. Scalar
scalar = torch.tensor(5)

# 2. Vector
vector = torch.tensor([2, 4, 6, 8])

# 3. Matrix
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

# 4. Three-dimensional tensor
tensor_3d = torch.tensor([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

# Display tensors and dimensions
for name, value in [
    ("Scalar", scalar),
    ("Vector", vector),
    ("Matrix", matrix),
    ("3D Tensor", tensor_3d)
]:
    print(f"\n{name}")
    print("Value:\n", value)
    print("Shape:", value.shape)
    print("Dimensions:", value.ndim)
    print("Data type:", value.dtype)
