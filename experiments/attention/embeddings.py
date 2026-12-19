
import torch
import torch.nn as nn
import json
import numpy as np


# ---------------------------------------
# 1. Load vocabulary
# ---------------------------------------

with open("data/vocab.json", "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = len(vocabulary)

print("Vocabulary size:", vocab_size)


# ---------------------------------------
# 2. Define embedding configuration
# ---------------------------------------

embedding_dim = 64

# Create embedding layer
embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)


# ---------------------------------------
# 3. Load sample token IDs
# ---------------------------------------

train_data = np.load("data/train.npy")

token_ids = torch.tensor(
    train_data[:5].astype(np.int64),
    dtype=torch.long
)

print("\nInput token IDs:")
print(token_ids)


# ---------------------------------------
# 4. Generate embeddings
# ---------------------------------------

embeddings = embedding_layer(token_ids)

print("\nGenerated embeddings:")
print(embeddings)


# ---------------------------------------
# 5. Inspect dimensions
# ---------------------------------------

print("\nEmbedding shape:", embeddings.shape)

print("Expected shape:", (5, embedding_dim))

print("Embedding matrix shape:",
      embedding_layer.weight.shape)


# ---------------------------------------
# 6. Test whether embeddings are learnable
# ---------------------------------------

print("\nRequires gradients:",
      embedding_layer.weight.requires_grad)

loss = embeddings.sum()

loss.backward()

print("Gradient generated:",
      embedding_layer.weight.grad is not None)


# ---------------------------------------
# 7. Validate
# ---------------------------------------

assert embeddings.shape == (5, 64)
assert embedding_layer.weight.shape == (65, 64)
assert embedding_layer.weight.grad is not None

print("\nEmbedding experiment successful!")
