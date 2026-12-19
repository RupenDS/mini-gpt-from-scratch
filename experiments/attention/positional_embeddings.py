
import torch
import torch.nn as nn

import sys
import os

# Allow importing data_loader from project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data_loader import get_batch, train_data


# ---------------------------------------
# 1. Model configuration
# ---------------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64
VOCAB_SIZE = 65


# ---------------------------------------
# 2. Generate a training batch
# ---------------------------------------

xb, yb = get_batch(
    train_data,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE
)

print("Token input shape:", xb.shape)


# ---------------------------------------
# 3. Create token embedding layer
# ---------------------------------------

token_embedding = nn.Embedding(
    VOCAB_SIZE,
    EMBEDDING_DIM
)

token_embeddings = token_embedding(xb)

print("Token embedding shape:",
      token_embeddings.shape)


# ---------------------------------------
# 4. Create positional embedding layer
# ---------------------------------------

position_embedding = nn.Embedding(
    BLOCK_SIZE,
    EMBEDDING_DIM
)

# Generate position IDs: 0 to 63
positions = torch.arange(BLOCK_SIZE)

position_embeddings = position_embedding(positions)

print("Position IDs shape:", positions.shape)

print("Position embedding shape:",
      position_embeddings.shape)


# ---------------------------------------
# 5. Combine both embeddings
# ---------------------------------------

input_embeddings = (
    token_embeddings + position_embeddings
)

print("\nCombined embedding shape:",
      input_embeddings.shape)


# ---------------------------------------
# 6. Check gradient tracking
# ---------------------------------------

loss = input_embeddings.sum()

loss.backward()

print("\nToken embedding gradients:",
      token_embedding.weight.grad is not None)

print("Position embedding gradients:",
      position_embedding.weight.grad is not None)


# ---------------------------------------
# 7. Validation
# ---------------------------------------

assert token_embeddings.shape == (4, 64, 64)

assert position_embeddings.shape == (64, 64)

assert input_embeddings.shape == (4, 64, 64)

assert token_embedding.weight.grad is not None

assert position_embedding.weight.grad is not None

print("\nPositional embedding experiment successful!")
