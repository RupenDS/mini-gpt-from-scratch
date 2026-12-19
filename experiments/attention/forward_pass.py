
import torch
import torch.nn as nn
import torch.nn.functional as F

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64
VOCAB_SIZE = 65

# Simulate combined embeddings from our previous experiment
x = torch.randn(BATCH_SIZE, BLOCK_SIZE, EMBEDDING_DIM)

print("Input shape:", x.shape)

# Linear transformation
linear_layer = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)

x = linear_layer(x)

print("After linear layer:", x.shape)

# Non-linear activation
x = F.relu(x)

print("After ReLU:", x.shape)

# Predict scores for every possible next character
output_layer = nn.Linear(EMBEDDING_DIM, VOCAB_SIZE)

logits = output_layer(x)

print("Logits shape:", logits.shape)

# Probability distribution for the last position
probabilities = F.softmax(logits[0, -1], dim=-1)

print("Probability shape:", probabilities.shape)
print("Sum of probabilities:", probabilities.sum().item())

print("\nForward propagation successful!")
