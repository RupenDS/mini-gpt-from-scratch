
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os

# Import project data loader
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data_loader import get_batch, train_data, val_data

# Configuration
BATCH_SIZE = 32
BLOCK_SIZE = 64
VOCAB_SIZE = 65

MAX_ITERATIONS = 3000
LEARNING_RATE = 0.001
EVAL_INTERVAL = 300
EVAL_ITERATIONS = 20


# Bigram Language Model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Each character ID maps directly to 65 prediction scores
        self.token_embedding_table = nn.Embedding(
            VOCAB_SIZE,
            VOCAB_SIZE
        )

    def forward(self, idx, targets=None):

        # idx shape: [batch, sequence]
        # logits shape: [batch, sequence, vocabulary]
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            batch_size, sequence_length, vocab_size = logits.shape

            logits = logits.view(
                batch_size * sequence_length,
                vocab_size
            )

            targets = targets.view(
                batch_size * sequence_length
            )

            loss = F.cross_entropy(logits, targets)

        return logits, loss


# Evaluate model on training and validation data
@torch.no_grad()
def estimate_loss(model):

    model.eval()

    results = {}

    for split, data in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = []

        for _ in range(EVAL_ITERATIONS):

            xb, yb = get_batch(
                data,
                batch_size=BATCH_SIZE,
                block_size=BLOCK_SIZE
            )

            _, loss = model(xb, yb)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# Initialize model
model = BigramLanguageModel()

# AdamW optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Starting Bigram Language Model training...\n")

# Training loop
for step in range(MAX_ITERATIONS + 1):

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss(model)

        print(
            f"Step {step:4d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f}"
        )

    # Get training batch
    xb, yb = get_batch(
        train_data,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE
    )

    # Forward pass
    logits, loss = model(xb, yb)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Update model parameters
    optimizer.step()


print("\nTraining completed!")

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)
