
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reproducibility
torch.manual_seed(42)

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64
HEAD_SIZE = 16

# Simulate input embeddings
x = torch.randn(
    BATCH_SIZE,
    BLOCK_SIZE,
    EMBEDDING_DIM
)

print("Input shape:", x.shape)

# Three learnable projections
key_layer = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)
query_layer = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)
value_layer = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)

# Generate Keys, Queries and Values
keys = key_layer(x)
queries = query_layer(x)
values = value_layer(x)

print("Keys shape:", keys.shape)
print("Queries shape:", queries.shape)
print("Values shape:", values.shape)

# Calculate attention scores
attention_scores = queries @ keys.transpose(-2, -1)

# Scale attention scores
attention_scores = attention_scores * (HEAD_SIZE ** -0.5)

print("Attention scores shape:", attention_scores.shape)

# Causal mask: prevent looking at future tokens
mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))

attention_scores = attention_scores.masked_fill(
    mask == 0,
    float("-inf")
)

# Convert scores into probabilities
attention_weights = F.softmax(attention_scores, dim=-1)

print("Attention weights shape:", attention_weights.shape)

# Combine information from values
output = attention_weights @ values

print("Attention output shape:", output.shape)

# Verify causal masking
print("\nAttention weights for first token:")
print(attention_weights[0, 0, :8])

# Verify no attention to future tokens
assert torch.all(attention_weights[:, 0, 1:] == 0)

# Verify attention weights sum to 1
assert torch.allclose(
    attention_weights.sum(dim=-1),
    torch.ones(BATCH_SIZE, BLOCK_SIZE),
    atol=1e-5
)

print("\nSelf-attention experiment successful!")
