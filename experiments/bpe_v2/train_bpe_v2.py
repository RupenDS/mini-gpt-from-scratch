
import os
import sys
import math
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.gpt_bpe_v2 import GPTLanguageModelV2
from data_loader_bpe import get_batch, train_data, val_data


# --------------------------------
# 1. Configuration
# --------------------------------

DEVICE = "cpu"

BATCH_SIZE = 4
BLOCK_SIZE = 128

MAX_ITERATIONS = 5000

MAX_LR = 0.0003
MIN_LR = 0.00003

EVAL_INTERVAL = 250
EVAL_ITERATIONS = 10

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT, "checkpoints"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

LATEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "mini_gpt_bpe_v2.pt"
)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "best_mini_gpt_bpe_v2.pt"
)

torch.manual_seed(42)
torch.set_num_threads(2)


# --------------------------------
# 2. Learning rate scheduler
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

            _, loss = model(xb, yb)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# --------------------------------
# 4. Checkpoint saving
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
            "vocab_size": 265,
            "block_size": BLOCK_SIZE,
            "embedding_dim": 64,
            "num_layers": 2,
            "num_heads": 4
        },
        path
    )


# --------------------------------
# 5. Initialize model
# --------------------------------

model = GPTLanguageModelV2().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=MAX_LR
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("=" * 60)
print("MINIGPT BPE V2 TRAINING")
print("=" * 60)

print("Device:", DEVICE)
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))
print("Vocabulary size:", 265)
print("Context length:", BLOCK_SIZE)
print("Batch size:", BATCH_SIZE)
print("Model parameters:", total_parameters)
print("Maximum iterations:", MAX_ITERATIONS)
print("Maximum learning rate:", MAX_LR)

print("\nStarting training from scratch...\n")


# --------------------------------
# 6. Training loop
# --------------------------------

best_val_loss = float("inf")

for step in range(MAX_ITERATIONS):

    current_lr = get_lr(step)

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss(model)

        print(
            f"Step {step:5d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f} | "
            f"LR: {current_lr:.7f}"
        )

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

            print("Best v2 checkpoint saved.")

        save_checkpoint(
            LATEST_CHECKPOINT,
            model,
            optimizer,
            step,
            losses["train"],
            losses["val"]
        )

    # Training batch
    xb, yb = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE
    )

    xb = xb.to(DEVICE)
    yb = yb.to(DEVICE)

    # Forward and backward pass
    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()


# --------------------------------
# 7. Final evaluation
# --------------------------------

final_losses = estimate_loss(model)

print("\n" + "=" * 60)
print("MINIGPT BPE V2 TRAINING COMPLETED")
print("=" * 60)

print("Final training loss:", round(final_losses["train"], 4))
print("Final validation loss:", round(final_losses["val"], 4))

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
