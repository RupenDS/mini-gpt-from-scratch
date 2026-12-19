
import os
import sys
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.transformer_block_v2 import TransformerBlockV2


# --------------------------------
# 1. Model configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 128

EMBEDDING_DIM = 64
NUM_LAYERS = 2

TOKENIZER_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "bpe_tokenizer.json"
)

with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
    tokenizer_data = json.load(file)

VOCAB_SIZE = len(tokenizer_data["vocab"])


# --------------------------------
# 2. GPT Language Model v2
# --------------------------------

class GPTLanguageModelV2(nn.Module):

    def __init__(self):

        super().__init__()

        # Token embeddings
        self.token_embedding_table = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM
        )

        # Positional embeddings
        self.position_embedding_table = nn.Embedding(
            BLOCK_SIZE,
            EMBEDDING_DIM
        )

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlockV2()
                for _ in range(NUM_LAYERS)
            ]
        )

        # Final normalization
        self.final_layer_norm = nn.LayerNorm(
            EMBEDDING_DIM
        )

        # Language model output head
        self.language_model_head = nn.Linear(
            EMBEDDING_DIM,
            VOCAB_SIZE
        )


    # --------------------------------
    # Forward pass
    # --------------------------------

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > BLOCK_SIZE:
            raise ValueError(
                "Input sequence exceeds context length."
            )

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = self.position_embedding_table(
            positions
        )

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.final_layer_norm(x)

        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            logits = logits.reshape(-1, VOCAB_SIZE)
            targets = targets.reshape(-1)

            loss = F.cross_entropy(logits, targets)

        return logits, loss


    # --------------------------------
    # Text generation
    # --------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -BLOCK_SIZE:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            logits = logits / temperature

            if top_k is not None:

                k = min(top_k, logits.size(-1))

                values, indices = torch.topk(logits, k)

                filtered_logits = torch.full_like(
                    logits,
                    float("-inf")
                )

                filtered_logits.scatter_(
                    1,
                    indices,
                    values
                )

                logits = filtered_logits

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx


# --------------------------------
# 3. Architecture test
# --------------------------------

if __name__ == "__main__":

    torch.manual_seed(42)

    model = GPTLanguageModelV2()

    x = torch.randint(
        0,
        VOCAB_SIZE,
        (BATCH_SIZE, BLOCK_SIZE)
    )

    y = torch.randint(
        0,
        VOCAB_SIZE,
        (BATCH_SIZE, BLOCK_SIZE)
    )

    logits, loss = model(x, y)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("=" * 50)
    print("MINIGPT BPE V2 ARCHITECTURE TEST")
    print("=" * 50)

    print("Vocabulary size:", VOCAB_SIZE)
    print("Context length:", BLOCK_SIZE)
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Logits shape:", logits.shape)
    print("Initial loss:", loss.item())
    print("Total parameters:", total_parameters)

    loss.backward()

    assert logits.shape == (
        BATCH_SIZE * BLOCK_SIZE,
        VOCAB_SIZE
    )

    assert torch.isfinite(loss)

    assert (
        model.language_model_head.weight.grad is not None
    )

    print("\nGPT v2 architecture test passed!")
