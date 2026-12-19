
import os
import sys
import math
import torch

# --------------------------------
# 1. Project imports
# --------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.gpt_bpe import GPTLanguageModel
from data_loader_bpe import (
    get_batch,
    train_data,
    val_data
)


# --------------------------------
# 2. Training configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64

MAX_ITERATIONS = 5000

MAX_LR = 0.0003
MIN_LR = 0.00003

EVAL_INTERVAL = 250
EVAL_ITERATIONS = 10

DEVICE = "cpu"

LATEST_CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "mini_gpt_bpe.pt"
)

BEST_CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "best_mini_gpt_bpe.pt"
)

os.makedirs(
    os.path.dirname(LATEST_CHECKPOINT),
    exist_ok=True
)

torch.manual_seed(42)


# --------------------------------
# 3. Learning rate scheduler
# --------------------------------

def get_lr(step):

    progress = step / (MAX_ITERATIONS - 1)

    cosine_decay = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return MIN_LR + (
        MAX_LR - MIN_LR
    ) * cosine_decay


# --------------------------------
# 4. Estimate training/validation loss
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
# 5. Save checkpoint
# --------------------------------

def save_checkpoint(
    path,
    model,
    optimizer,
    iteration,
    train_loss,
    val_loss
):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iterations": iteration,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "vocab_size": model.token_embedding_table.num_embeddings,
            "block_size": BLOCK_SIZE,
            "embedding_dim": model.token_embedding_table.embedding_dim
        },
        path
    )


# --------------------------------
# 6. Initialize model
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=MAX_LR
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("=" * 55)
print("MINIGPT BPE TRAINING")
print("=" * 55)

print("Device:", DEVICE)
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))
print("Model parameters:", total_parameters)
print("Maximum iterations:", MAX_ITERATIONS)
print("Dropout:", 0.1)

print("\nStarting training...\n")


# --------------------------------
# 7. Training loop
# --------------------------------

best_val_loss = float("inf")

for step in range(MAX_ITERATIONS):

    current_lr = get_lr(step)

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    # Periodic evaluation
    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss(model)

        print(
            f"Step {step:5d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        # Save best checkpoint
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            save_checkpoint(
                BEST_CHECKPOINT,
                model,
                optimizer,
                step,
                losses["train"],
                losses["val"]
            )

            print("Best checkpoint saved.")

        # Save latest checkpoint
        save_checkpoint(
            LATEST_CHECKPOINT,
            model,
            optimizer,
            step,
            losses["train"],
            losses["val"]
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

    optimizer.step()


# --------------------------------
# 8. Final evaluation
# --------------------------------

final_losses = estimate_loss(model)

print("\n" + "=" * 55)
print("BPE TRAINING COMPLETED")
print("=" * 55)

print(
    f"Final training loss: "
    f"{final_losses['train']:.4f}"
)

print(
    f"Final validation loss: "
    f"{final_losses['val']:.4f}"
)

# Update best checkpoint if final model is better
if final_losses["val"] < best_val_loss:

    best_val_loss = final_losses["val"]

    save_checkpoint(
        BEST_CHECKPOINT,
        model,
        optimizer,
        MAX_ITERATIONS,
        final_losses["train"],
        final_losses["val"]
    )

    print("Final model is the new best checkpoint.")

# Save final model
save_checkpoint(
    LATEST_CHECKPOINT,
    model,
    optimizer,
    MAX_ITERATIONS,
    final_losses["train"],
    final_losses["val"]
)

print("\nLatest checkpoint:", LATEST_CHECKPOINT)
print("Best checkpoint:", BEST_CHECKPOINT)
print("Best validation loss:", round(best_val_loss, 4))
