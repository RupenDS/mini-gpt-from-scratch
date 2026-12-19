
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Configuration
BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64
NUM_HEADS = 4
HEAD_SIZE = EMBEDDING_DIM // NUM_HEADS


class Head(nn.Module):

    def __init__(self):
        super().__init__()

        self.key = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)
        self.query = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)
        self.value = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

    def forward(self, x):

        B, T, C = x.shape

        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)

        scores = queries @ keys.transpose(-2, -1)

        scores = scores * (HEAD_SIZE ** -0.5)

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ values

        return output


class MultiHeadAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.heads = nn.ModuleList(
            [Head() for _ in range(NUM_HEADS)]
        )

        self.projection = nn.Linear(
            EMBEDDING_DIM,
            EMBEDDING_DIM
        )

    def forward(self, x):

        # Run all heads independently
        head_outputs = [
            head(x) for head in self.heads
        ]

        # Concatenate outputs
        concatenated = torch.cat(
            head_outputs,
            dim=-1
        )

        # Final linear projection
        output = self.projection(concatenated)

        return output


# Test multi-head attention
x = torch.randn(
    BATCH_SIZE,
    BLOCK_SIZE,
    EMBEDDING_DIM
)

print("Input shape:", x.shape)

model = MultiHeadAttention()

output = model(x)

print("Number of heads:", NUM_HEADS)
print("Dimension per head:", HEAD_SIZE)
print("Output shape:", output.shape)

# Check gradient flow
loss = output.sum()
loss.backward()

print(
    "Gradient exists:",
    model.projection.weight.grad is not None
)

assert output.shape == (4, 64, 64)
assert model.projection.weight.grad is not None

print("\nMulti-head attention successful!")
