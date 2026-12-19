
import sys
import torch
import numpy as np
import matplotlib

print("=" * 45)
print("       MINIGPT ENVIRONMENT CHECK")
print("=" * 45)

print("Python version:", sys.version)
print("Python executable:", sys.executable)
print("PyTorch version:", torch.__version__)
print("NumPy version:", np.__version__)
print("Matplotlib version:", matplotlib.__version__)

print("CUDA available:", torch.cuda.is_available())

# Test tensor operations
x = torch.tensor(
    [[1, 2], [3, 4]],
    dtype=torch.float32
)

y = torch.matmul(x, x)

print("\nTensor multiplication:")
print(y)

print("\nEnvironment setup successful!")
