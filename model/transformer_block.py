import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------
# Configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64
EMBEDDING_DIM = 64

NUM_HEADS = 4
HEAD_SIZE = EMBEDDING_DIM // NUM_HEADS

DROPOUT = 0.1


# --------------------------------
# 1. Single self-attention head
# --------------------------------


class Head(nn.Module):
    def __init__(self):
        super().__init__()

        self.key = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)

        self.query = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)

        self.value = nn.Linear(EMBEDDING_DIM, HEAD_SIZE, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.attention_dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape

        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)

        scores = queries @ keys.transpose(-2, -1)

        scores = scores * (HEAD_SIZE**-0.5)

        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        # Apply dropout to attention weights
        weights = self.attention_dropout(weights)

        output = weights @ values

        return output


# --------------------------------
# 2. Multi-head self-attention
# --------------------------------


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.heads = nn.ModuleList([Head() for _ in range(NUM_HEADS)])

        self.projection = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)

        self.projection_dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]

        concatenated = torch.cat(head_outputs, dim=-1)

        output = self.projection(concatenated)

        output = self.projection_dropout(output)

        return output


# --------------------------------
# 3. Feed-forward network
# --------------------------------


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 4 * EMBEDDING_DIM),
            nn.ReLU(),
            nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------
# 4. Complete Transformer block
# --------------------------------


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()

        self.feed_forward = FeedForward()

        self.layer_norm_1 = nn.LayerNorm(EMBEDDING_DIM)

        self.layer_norm_2 = nn.LayerNorm(EMBEDDING_DIM)

    def forward(self, x):
        # Attention with residual connection
        x = x + self.attention(self.layer_norm_1(x))

        # Feed-forward with residual connection
        x = x + self.feed_forward(self.layer_norm_2(x))

        return x


# --------------------------------
# 5. Test Transformer block
# --------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, EMBEDDING_DIM)

    transformer = TransformerBlock()

    # Training mode: dropout active
    transformer.train()

    output = transformer(x)

    print("Training output shape:", output.shape)

    # Verify gradients
    loss = output.sum()
    loss.backward()

    assert transformer.attention.heads[0].query.weight.grad is not None

    assert transformer.feed_forward.network[0].weight.grad is not None

    # Evaluation mode: dropout disabled
    transformer.eval()

    with torch.no_grad():
        eval_output_1 = transformer(x)
        eval_output_2 = transformer(x)

    assert torch.allclose(eval_output_1, eval_output_2)

    print("Evaluation outputs are deterministic.")
    print("Dropout experiment successful!")
