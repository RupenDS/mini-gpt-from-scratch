
import torch
import torch.nn as nn

torch.manual_seed(42)

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # Expand dimensions
            nn.Linear(EMBEDDING_DIM, 4 * EMBEDDING_DIM),

            # Non-linear activation
            nn.ReLU(),

            # Project back to original dimension
            nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM)
        )

    def forward(self, x):
        return self.network(x)


# Test
x = torch.randn(
    BATCH_SIZE,
    BLOCK_SIZE,
    EMBEDDING_DIM
)

print("Input shape:", x.shape)

model = FeedForward()

output = model(x)

print("Output shape:", output.shape)

# Check gradient flow
loss = output.sum()
loss.backward()

print(
    "Gradient exists:",
    model.network[0].weight.grad is not None
)

assert output.shape == (4, 64, 64)

print("\nFeed-forward network successful!")
