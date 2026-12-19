
import os
import sys
import math
import torch
import torch.nn as nn

# Make the project root available for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from model.gpt import GPTLanguageModel
from data_loader import get_batch, train_data, val_data

# --------------------------------
# 1. Configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64

ADDITIONAL_ITERATIONS = 5000

MAX_LR = 0.0001
MIN_LR = 0.00001

EVAL_INTERVAL = 150
EVAL_ITERATIONS = 10

DEVICE = "cpu"

RESUME_CHECKPOINT = "checkpoints/mini_gpt_cosine.pt"
LATEST_CHECKPOINT = "checkpoints/mini_gpt_dropout.pt"
BEST_CHECKPOINT = "checkpoints/best_mini_gpt_dropout.pt"

torch.manual_seed(42)

# --------------------------------
# 2. Learning-rate scheduler
# --------------------------------

def get_lr(step):
    progress = step / (ADDITIONAL_ITERATIONS - 1)

    cosine_decay = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return MIN_LR + (MAX_LR - MIN_LR) * cosine_decay


# --------------------------------
# 3. Loss evaluation
# --------------------------------

@torch.no_grad()
def estimate_loss(model):

    model.eval()

    results = {}

    for split, data in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = torch.zeros(EVAL_ITERATIONS)

        for k in range(EVAL_ITERATIONS):

            xb, yb = get_batch(
                data,
                BATCH_SIZE,
                BLOCK_SIZE
            )

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            logits, loss = model(xb, yb)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# --------------------------------
# 4. Load model and checkpoint
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=MAX_LR
)

checkpoint = torch.load(
    RESUME_CHECKPOINT,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)

start_iteration = checkpoint["iterations"]

# Track the best validation loss specifically
# within this dropout experiment.
best_val_loss = float("inf")

print("Previous training iterations:", start_iteration)
print("Starting dropout training...")
print("Dropout probability: 0.1")


# --------------------------------
# 5. Training loop
# --------------------------------

for step in range(ADDITIONAL_ITERATIONS):

    current_iteration = start_iteration + step + 1

    # Update learning rate
    lr = get_lr(step)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Evaluate periodically
    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss(model)

        print(
            f"Step {current_iteration:5d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f} | "
            f"LR: {lr:.7f}"
        )

        # Save best dropout checkpoint
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "iterations": current_iteration,
                    "best_val_loss": best_val_loss
                },
                BEST_CHECKPOINT
            )

            print("Best dropout checkpoint saved.")

        # Save latest checkpoint periodically
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "iterations": current_iteration,
                "best_val_loss": best_val_loss
            },
            LATEST_CHECKPOINT
        )

    # Get training batch
    xb, yb = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE
    )

    xb = xb.to(DEVICE)
    yb = yb.to(DEVICE)

    # Forward pass
    logits, loss = model(xb, yb)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update model parameters
    optimizer.step()


# --------------------------------
# 6. Final evaluation and save
# --------------------------------

final_losses = estimate_loss(model)

print("\nDropout training completed.")

print(
    f"Final Train Loss: {final_losses['train']:.4f}"
)

print(
    f"Final Validation Loss: {final_losses['val']:.4f}"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iterations": start_iteration + ADDITIONAL_ITERATIONS,
        "best_val_loss": best_val_loss,
        "final_train_loss": final_losses["train"],
        "final_val_loss": final_losses["val"]
    },
    LATEST_CHECKPOINT
)

print("\nLatest checkpoint:", LATEST_CHECKPOINT)
print("Best checkpoint:", BEST_CHECKPOINT)
