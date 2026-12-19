import torch
import torch.nn as nn
import torch.nn.functional as F

import json
import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data_loader import get_batch, train_data
from model.transformer_block import TransformerBlock


# -----------------------------
# GPT Configuration
# -----------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64
VOCAB_SIZE = 65
EMBEDDING_DIM = 64
NUM_LAYERS = 2


# -----------------------------
# GPT Language Model
# -----------------------------


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Character embeddings
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIM)

        # Positional embeddings
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, EMBEDDING_DIM)

        # Stack Transformer blocks
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(NUM_LAYERS)])

        # Final normalization
        self.final_layer_norm = nn.LayerNorm(EMBEDDING_DIM)

        # Predict next character
        self.language_model_head = nn.Linear(EMBEDDING_DIM, VOCAB_SIZE)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        if T > BLOCK_SIZE:
            raise ValueError("Input sequence exceeds context length.")

        # Token embeddings
        token_embeddings = self.token_embedding_table(idx)

        # Position embeddings
        positions = torch.arange(T, device=idx.device)

        position_embeddings = self.position_embedding_table(positions)

        # Combine embeddings
        x = token_embeddings + position_embeddings

        # Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.final_layer_norm(x)

        # Generate logits
        logits = self.language_model_head(x)

        loss = None

        if targets is not None:
            logits = logits.reshape(-1, VOCAB_SIZE)
            targets = targets.reshape(-1)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        for _ in range(max_new_tokens):
            # Keep the latest context
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Select final position
            logits = logits[:, -1, :]

            # Apply temperature
            logits = logits / temperature

            # Apply Top-k filtering
            if top_k is not None:
                k = min(top_k, logits.size(-1))

                values, indices = torch.topk(logits, k)

                filtered_logits = torch.full_like(logits, float("-inf"))

                filtered_logits.scatter_(1, indices, values)

                logits = filtered_logits

            # Convert to probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Sample next character
            next_token = torch.multinomial(probabilities, num_samples=1)

            # Append token
            idx = torch.cat((idx, next_token), dim=1)

        return idx


# -----------------------------
# Test the complete GPT model
# -----------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    model = GPTLanguageModel()

    # Get a real batch from Shakespeare dataset
    xb, yb = get_batch(train_data, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE)

    print("Input shape:", xb.shape)
    print("Target shape:", yb.shape)

    # Forward propagation
    logits, loss = model(xb, yb)

    print("Logits shape:", logits.shape)
    print("Initial loss:", loss.item())

    # Count parameters
    total_parameters = sum(p.numel() for p in model.parameters())

    print("Total parameters:", total_parameters)

    # Verify backpropagation
    loss.backward()

    print("Gradient exists:", model.language_model_head.weight.grad is not None)

    # Test text generation
    start_token = torch.zeros((1, 1), dtype=torch.long)

    generated = model.generate(start_token, max_new_tokens=10)

    print("Generated token shape:", generated.shape)

    # Assertions
    assert logits.shape == (BATCH_SIZE * BLOCK_SIZE, VOCAB_SIZE)
    assert generated.shape == (1, 11)
    assert torch.isfinite(loss)

    print("\nGPT model successfully assembled!")
