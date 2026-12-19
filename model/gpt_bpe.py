
import os
import sys
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------
# 1. Project imports
# --------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.transformer_block import TransformerBlock
from data_loader_bpe import (
    get_batch,
    train_data
)


# --------------------------------
# 2. GPT Configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64

EMBEDDING_DIM = 64
NUM_LAYERS = 2

# Load vocabulary size from BPE tokenizer
with open(
    os.path.join(PROJECT_ROOT, "data", "bpe_tokenizer.json"),
    "r",
    encoding="utf-8"
) as file:

    tokenizer_data = json.load(file)

VOCAB_SIZE = len(tokenizer_data["vocab"])


# --------------------------------
# 3. GPT Language Model
# --------------------------------

class GPTLanguageModel(nn.Module):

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
                TransformerBlock()
                for _ in range(NUM_LAYERS)
            ]
        )

        # Final normalization
        self.final_layer_norm = nn.LayerNorm(
            EMBEDDING_DIM
        )

        # Output projection
        self.language_model_head = nn.Linear(
            EMBEDDING_DIM,
            VOCAB_SIZE
        )


    # --------------------------------
    # 4. Forward pass
    # --------------------------------

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > BLOCK_SIZE:
            raise ValueError(
                "Input sequence exceeds context length."
            )

        # Token embeddings
        token_embeddings = self.token_embedding_table(idx)

        # Position embeddings
        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = self.position_embedding_table(
            positions
        )

        # Combine embeddings
        x = token_embeddings + position_embeddings

        # Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.final_layer_norm(x)

        # Predict next token
        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            logits = logits.reshape(
                -1,
                VOCAB_SIZE
            )

            targets = targets.reshape(-1)

            loss = F.cross_entropy(
                logits,
                targets
            )

        return logits, loss


    # --------------------------------
    # 5. Text generation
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
            raise ValueError(
                "Temperature must be positive."
            )

        for _ in range(max_new_tokens):

            # Keep the latest context
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Final position
            logits = logits[:, -1, :]

            # Temperature
            logits = logits / temperature

            # Top-k filtering
            if top_k is not None:

                k = min(
                    top_k,
                    logits.size(-1)
                )

                values, indices = torch.topk(
                    logits,
                    k
                )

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

            # Probability distribution
            probabilities = F.softmax(
                logits,
                dim=-1
            )

            # Sample next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append token
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx


# --------------------------------
# 6. Architecture test
# --------------------------------

if __name__ == "__main__":

    torch.manual_seed(42)

    model = GPTLanguageModel()

    # Get a real BPE batch
    xb, yb = get_batch(
        train_data,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE
    )

    print("=" * 50)
    print("MINIGPT BPE ARCHITECTURE TEST")
    print("=" * 50)

    print("\nVocabulary size:", VOCAB_SIZE)

    print("Input shape:", xb.shape)
    print("Target shape:", yb.shape)

    # Forward pass
    logits, loss = model(xb, yb)

    print("\nLogits shape:", logits.shape)

    print("Initial loss:", loss.item())

    # Parameter count
    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Total parameters:", total_parameters)

    # Backpropagation
    loss.backward()

    print(
        "Gradient exists:",
        model.language_model_head.weight.grad is not None
    )

    # Generation test
    start_token = torch.zeros(
        (1, 1),
        dtype=torch.long
    )

    generated = model.generate(
        start_token,
        max_new_tokens=10
    )

    print(
        "\nGenerated token shape:",
        generated.shape
    )

    # Assertions
    assert logits.shape == (
        BATCH_SIZE * BLOCK_SIZE,
        VOCAB_SIZE
    )

    assert generated.shape == (1, 11)

    assert torch.isfinite(loss)

    print("\nBPE GPT architecture test passed!")
