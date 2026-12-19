import os
import sys
import torch

# --------------------------------
# 1. Project imports
# --------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.append(PROJECT_ROOT)

from model.gpt import GPTLanguageModel
from data_loader import get_batch, val_data

# --------------------------------
# 2. Configuration
# --------------------------------

DEVICE = "cpu"

BATCH_SIZE = 4
BLOCK_SIZE = 64

NUM_EVAL_BATCHES = 100

CHECKPOINTS = {
    "Best Cosine": "checkpoints/best_mini_gpt_cosine.pt",
    "Best Dropout": "checkpoints/best_mini_gpt_dropout.pt",
}

# --------------------------------
# 3. Create fixed validation batches
# --------------------------------

# Generate the batches only once.
# Both models will be evaluated on these exact batches.

torch.manual_seed(2026)

validation_batches = []

for _ in range(NUM_EVAL_BATCHES):
    xb, yb = get_batch(val_data, BATCH_SIZE, BLOCK_SIZE)

    validation_batches.append((xb, yb))

print("Fixed validation batches created.")

# --------------------------------
# 4. Load model
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

# --------------------------------
# 5. Evaluation function
# --------------------------------


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])

    # Disable dropout during evaluation
    model.eval()

    total_loss = 0.0

    for xb, yb in validation_batches:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        logits, loss = model(xb, yb)

        total_loss += loss.item()

    average_loss = total_loss / NUM_EVAL_BATCHES

    return average_loss


# --------------------------------
# 6. Compare checkpoints
# --------------------------------

results = {}

for model_name, checkpoint_path in CHECKPOINTS.items():
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    loss = evaluate_checkpoint(checkpoint_path)

    results[model_name] = loss

    print(f"{model_name}: Validation Loss = {loss:.4f}")


# --------------------------------
# 7. Display comparison
# --------------------------------

print("\n========== FINAL COMPARISON ==========")

for model_name, loss in results.items():
    print(f"{model_name:<20}: {loss:.4f}")

if results["Best Cosine"] < results["Best Dropout"]:
    print("\nWinner: Best Cosine checkpoint")

elif results["Best Dropout"] < results["Best Cosine"]:
    print("\nWinner: Best Dropout checkpoint")

else:
    print("\nBoth checkpoints have equal validation loss.")
