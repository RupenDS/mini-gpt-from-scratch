import torch
import torch.nn as nn
import os
import sys
import math

# --------------------------------
# Project paths
# --------------------------------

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

ADDITIONAL_ITERATIONS = 5000

MAX_LR = 0.0003
MIN_LR = 0.00003

EVAL_INTERVAL = 150
EVAL_ITERATIONS = 10

DEVICE = "cpu"

torch.manual_seed(42)
torch.set_num_threads(2)


# --------------------------------
# Checkpoint paths
# --------------------------------

CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

RESUME_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "mini_gpt.pt")

LATEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "mini_gpt_cosine.pt")

BEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "best_mini_gpt_cosine.pt")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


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
# Initialize model and optimizer
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR)


# --------------------------------
# Load original checkpoint
# --------------------------------

if not os.path.exists(RESUME_CHECKPOINT):
    raise FileNotFoundError(f"Starting checkpoint not found: {RESUME_CHECKPOINT}")

print("Loading original 10,000-iteration checkpoint...")

checkpoint = torch.load(RESUME_CHECKPOINT, map_location=DEVICE, weights_only=True)

model.load_state_dict(checkpoint["model_state_dict"])

optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

start_iteration = checkpoint["iterations"]

print("Checkpoint loaded successfully!")
print("Starting iteration:", start_iteration)


# --------------------------------
# Best validation tracking
# --------------------------------

best_val_loss = float("inf")


# --------------------------------
# Cosine learning-rate scheduler
# --------------------------------


def get_lr(step):
    progress = step / ADDITIONAL_ITERATIONS

    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

    return MIN_LR + (MAX_LR - MIN_LR) * cosine_decay


# --------------------------------
# Training information
# --------------------------------

total_parameters = sum(p.numel() for p in model.parameters())

end_iteration = start_iteration + ADDITIONAL_ITERATIONS

print("\nGPT cosine training started!")
print("Device:", DEVICE)
print("Parameters:", total_parameters)
print("Additional iterations:", ADDITIONAL_ITERATIONS)
print("Maximum learning rate:", MAX_LR)
print("Minimum learning rate:", MIN_LR)
print()


# --------------------------------
# Training loop
# --------------------------------

for step in range(start_iteration, end_iteration):
    # Update learning rate
    current_lr = get_lr(step - start_iteration)

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    # Evaluate periodically
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss(model)

        print(
            f"Step {step:5d} | "
            f"Train: {losses['train']:.4f} | "
            f"Validation: {losses['val']:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        # Save best cosine checkpoint
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "iterations": step,
                    "best_val_loss": best_val_loss,
                },
                BEST_CHECKPOINT,
            )

            print("New best cosine checkpoint saved!")

    # Get training batch
    xb, yb = get_batch(train_data, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE)

    xb = xb.to(DEVICE)
    yb = yb.to(DEVICE)

    # Forward propagation
    logits, loss = model(xb, yb)

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Gradient clipping
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Update parameters
    optimizer.step()


# --------------------------------
# Final evaluation
# --------------------------------

final_losses = estimate_loss(model)

print("\nFinal evaluation:")
print("Training loss:", round(final_losses["train"], 4))
print("Validation loss:", round(final_losses["val"], 4))


# --------------------------------
# Save final cosine checkpoint
# --------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iterations": end_iteration,
        "parameters": total_parameters,
        "final_train_loss": final_losses["train"],
        "final_val_loss": final_losses["val"],
    },
    LATEST_CHECKPOINT,
)

print("\nCosine training completed!")
print("Latest checkpoint:", LATEST_CHECKPOINT)
print("Best checkpoint:", BEST_CHECKPOINT)
print("Total iterations:", end_iteration)
