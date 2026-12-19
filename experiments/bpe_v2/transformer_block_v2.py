
import torch
import torch.nn as nn
import torch.nn.functional as F

# MiniGPT v2 configuration
BLOCK_SIZE = 128
EMBEDDING_DIM = 64
NUM_HEADS = 4
HEAD_SIZE = EMBEDDING_DIM // NUM_HEADS
DROPOUT = 0.1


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

        self.attention_dropout = nn.Dropout(DROPOUT)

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
        weights = self.attention_dropout(weights)

        return weights @ values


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

        self.projection_dropout = nn.Dropout(DROPOUT)

    def forward(self, x):

        head_outputs = [head(x) for head in self.heads]

        concatenated = torch.cat(head_outputs, dim=-1)

        output = self.projection(concatenated)

        return self.projection_dropout(output)


class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 4 * EMBEDDING_DIM),
            nn.ReLU(),
            nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlockV2(nn.Module):

    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()
        self.feed_forward = FeedForward()

        self.layer_norm_1 = nn.LayerNorm(EMBEDDING_DIM)
        self.layer_norm_2 = nn.LayerNorm(EMBEDDING_DIM)

    def forward(self, x):

        x = x + self.attention(self.layer_norm_1(x))

        x = x + self.feed_forward(self.layer_norm_2(x))

        return x


if __name__ == "__main__":

    torch.manual_seed(42)

    x = torch.randn(4, BLOCK_SIZE, EMBEDDING_DIM)

    model = TransformerBlockV2()

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape

    print("MiniGPT v2 Transformer block test passed!")
