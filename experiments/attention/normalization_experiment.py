
import torch
import torch.nn as nn

torch.manual_seed(42)

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64

# Input
x = torch.randn(
    BATCH_SIZE,
    BLOCK_SIZE,
    EMBEDDING_DIM
)

print("Original input shape:", x.shape)

# A simple neural network transformation
transformation = nn.Sequential(
    nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM),
    nn.ReLU(),
    nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
)

# Transform input
fx = transformation(x)

print("Transformed output shape:", fx.shape)

# Residual connection
residual_output = x + fx

print("After residual addition:", residual_output.shape)

# Layer normalization
layer_norm = nn.LayerNorm(EMBEDDING_DIM)

normalized_output = layer_norm(residual_output)

print("After LayerNorm:", normalized_output.shape)

# Check normalization statistics
sample = normalized_output[0, 0]

print("\nFirst token mean:", sample.mean().item())
print("First token variance:", sample.var(unbiased=False).item())

# Check gradient flow
loss = normalized_output.sum()
loss.backward()

print(
    "\nTransformation gradients:",
    transformation[0].weight.grad is not None
)

print(
    "LayerNorm gradients:",
    layer_norm.weight.grad is not None
)

assert normalized_output.shape == (4, 64, 64)

print("\nNormalization experiment successful!")
