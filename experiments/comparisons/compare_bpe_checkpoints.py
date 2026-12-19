
import torch

from model.gpt_bpe import GPTLanguageModel
from data_loader_bpe import get_batch, val_data

torch.manual_seed(1234)
torch.set_num_threads(2)

DEVICE = "cpu"
NUM_BATCHES = 100

CHECKPOINTS = {
    "Original (5K)": "checkpoints/best_mini_gpt_bpe.pt",
    "Extended (10K)": "checkpoints/best_mini_gpt_bpe_extended.pt",
}

# Generate validation batches once for a fair comparison.
validation_batches = [
    get_batch(val_data) for _ in range(NUM_BATCHES)
]


def evaluate_checkpoint(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = GPTLanguageModel().to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for x, y in validation_batches:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            _, loss = model(x, y)

            total_loss += loss.item()

    average_loss = total_loss / NUM_BATCHES

    return average_loss, checkpoint["iterations"]


print("\nBPE CHECKPOINT COMPARISON")
print("=" * 50)

results = {}

for name, path in CHECKPOINTS.items():

    loss, iteration = evaluate_checkpoint(path)

    results[name] = loss

    print(f"\nModel: {name}")
    print(f"Training iteration: {iteration}")
    print(f"Average validation loss: {loss:.4f}")


original_loss = results["Original (5K)"]
extended_loss = results["Extended (10K)"]

improvement = original_loss - extended_loss

print("\n" + "=" * 50)
print(f"Loss improvement: {improvement:.4f}")

if improvement > 0:
    print("WINNER: Extended checkpoint")
elif improvement < 0:
    print("WINNER: Original checkpoint")
else:
    print("Both checkpoints have equal validation loss.")
