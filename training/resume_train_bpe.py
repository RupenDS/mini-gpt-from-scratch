
import os
import sys
import math
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.gpt_bpe import GPTLanguageModel
from data_loader_bpe import get_batch, train_data, val_data

# --------------------------------
# Configuration
# --------------------------------

DEVICE = "cpu"

BATCH_SIZE = 4
BLOCK_SIZE = 64

ADDITIONAL_ITERATIONS = 5000

MAX_LR = 0.0001
MIN_LR = 0.00001

EVAL_INTERVAL = 250
EVAL_ITERATIONS = 20

RESUME_CHECKPOINT = os.path.join(
    PROJECT_ROOT, "checkpoints", "mini_gpt_bpe.pt"
)

LATEST_CHECKPOINT = os.path.join(
    PROJECT_ROOT, "checkpoints", "mini_gpt_bpe_extended.pt"
)

BEST_CHECKPOINT = os.path.join(
    PROJECT_ROOT, "checkpoints", "best_mini_gpt_bpe_extended.pt"
)

torch.manual_seed(42)


# --------------------------------
# Learning rate scheduler
# --------------------------------

def get_lr(step):

    progress = step / (ADDITIONAL_ITERATIONS - 1)

    cosine_decay = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return MIN_LR + (
        MAX_LR - MIN_LR
    ) * cosine_decay


# --------------------------------
# Loss evaluation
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
# Save checkpoint
# --------------------------------

def save_checkpoint(path, model, optimizer, iteration,
                    train_loss, val_loss):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iterations": iteration,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "vocab_size": model.token_embedding_table.num_embeddings,
            "block_size": BLOCK_SIZE
        },
        path
    )


# --------------------------------
# Load existing model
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

best_val_loss = float("inf")

print("Resuming from iteration:", start_iteration)
print("Starting extended BPE training...")


# --------------------------------
# Training loop
# --------------------------------

for step in range(ADDITIONAL_ITERATIONS):

    current_iteration = start_iteration + step + 1

    lr = get_lr(step)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss(model)

        print(
            f"Step {current_iteration:5d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f} | "
            f"LR: {lr:.7f}"
        )

        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            save_checkpoint(
                BEST_CHECKPOINT,
                model,
                optimizer,
                current_iteration,
                losses["train"],
                losses["val"]
            )

            print("Best extended checkpoint saved.")

        save_checkpoint(
            LATEST_CHECKPOINT,
            model,
            optimizer,
            current_iteration,
            losses["train"],
            losses["val"]
        )

    xb, yb = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE
    )

    xb = xb.to(DEVICE)
    yb = yb.to(DEVICE)

    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()


# --------------------------------
# Final evaluation
# --------------------------------

final_losses = estimate_loss(model)

print("\nExtended training completed.")

print("Final training loss:", round(final_losses["train"], 4))
print("Final validation loss:", round(final_losses["val"], 4))

save_checkpoint(
    LATEST_CHECKPOINT,
    model,
    optimizer,
    start_iteration + ADDITIONAL_ITERATIONS,
    final_losses["train"],
    final_losses["val"]
)

print("\nLatest checkpoint:", LATEST_CHECKPOINT)
print("Best extended checkpoint:", BEST_CHECKPOINT)
