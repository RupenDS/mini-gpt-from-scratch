import torch
import torch.nn as nn
import os
import sys
import json

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")

sys.path.append(PROJECT_ROOT)
sys.path.append(MODEL_DIR)

from data_loader import get_batch, train_data, val_data
from gpt import GPTLanguageModel


# --------------------------------
# Training configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64

MAX_ITERATIONS = 5000
LEARNING_RATE = 0.0003

EVAL_INTERVAL = 150
EVAL_ITERATIONS = 10

DEVICE = "cpu"

torch.manual_seed(42)
torch.set_num_threads(2)


# --------------------------------
# Evaluation function
# --------------------------------


@torch.no_grad()
def estimate_loss(model):
    model.eval()

    results = {}

    for split, dataset in [("train", train_data), ("val", val_data)]:
        losses = []

        for _ in range(EVAL_ITERATIONS):
            xb, yb = get_batch(dataset, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE)

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            _, loss = model(xb, yb)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# --------------------------------
# Initialize GPT
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

total_parameters = sum(p.numel() for p in model.parameters())

print("GPT training started!")
print("Device:", DEVICE)
print("Total parameters:", total_parameters)
print("Training iterations:", MAX_ITERATIONS)
print()


# --------------------------------
# Training loop
# --------------------------------


best_val_loss = float("inf")

for step in range(MAX_ITERATIONS):
    # --------------------------------
    # 1. Evaluate periodically
    # --------------------------------
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss(model)

        print(
            f"Step {step:4d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f}"
        )

        # Save best model based on validation loss
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "iterations": step,
                    "best_val_loss": best_val_loss,
                },
                os.path.join(PROJECT_ROOT, "checkpoints", "best_mini_gpt.pt"),
            )

            print("New best validation checkpoint saved!")

    # --------------------------------
    # 2. Get training batch
    # --------------------------------
    xb, yb = get_batch(train_data, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE)

    xb = xb.to(DEVICE)
    yb = yb.to(DEVICE)

    # --------------------------------
    # 3. Forward propagation
    # --------------------------------
    logits, loss = model(xb, yb)

    # --------------------------------
    # 4. Reset gradients
    # --------------------------------
    optimizer.zero_grad(set_to_none=True)

    # --------------------------------
    # 5. Backpropagation
    # --------------------------------
    loss.backward()

    # Gradient clipping
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # --------------------------------
    # 6. Update model parameters
    # --------------------------------
    optimizer.step()


# --------------------------------
# Save trained model
# --------------------------------

checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints")

os.makedirs(checkpoint_dir, exist_ok=True)

checkpoint_path = os.path.join(checkpoint_dir, "mini_gpt.pt")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iterations": MAX_ITERATIONS,
        "parameters": total_parameters,
    },
    checkpoint_path,
)

print("\nTraining completed!")

print("Checkpoint saved:", checkpoint_path)

# Final evaluation
final_losses = estimate_loss(model)

print("\nFinal results:")
print("Training loss:", round(final_losses["train"], 4))
print("Validation loss:", round(final_losses["val"], 4))
