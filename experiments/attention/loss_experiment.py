
import torch
import torch.nn as nn

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64
VOCAB_SIZE = 65

# Simulate input embeddings
x = torch.randn(BATCH_SIZE, BLOCK_SIZE, EMBEDDING_DIM)

# Simulate target character IDs
targets = torch.randint(
    low=0,
    high=VOCAB_SIZE,
    size=(BATCH_SIZE, BLOCK_SIZE)
)

# Neural network
linear = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
output_layer = nn.Linear(EMBEDDING_DIM, VOCAB_SIZE)

# Forward propagation
x = linear(x)
x = torch.relu(x)
logits = output_layer(x)

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)

# Reshape for cross-entropy
logits = logits.view(-1, VOCAB_SIZE)
targets = targets.view(-1)

print("Reshaped logits:", logits.shape)
print("Reshaped targets:", targets.shape)

# Calculate loss
loss_function = nn.CrossEntropyLoss()
loss = loss_function(logits, targets)

print("\nCross entropy loss:", loss.item())

# Backpropagation
loss.backward()

print("Output layer gradients:",
      output_layer.weight.grad is not None)

print("\nLoss experiment successful!")
