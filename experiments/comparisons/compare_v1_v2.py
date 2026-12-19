
import torch
import torch.nn.functional as F

from model.gpt_bpe import GPTLanguageModel
from model.gpt_bpe_v2 import GPTLanguageModelV2
from data_loader_bpe import val_data

torch.manual_seed(1234)
torch.set_num_threads(2)

DEVICE = "cpu"
NUM_BATCHES = 100
BATCH_SIZE = 4

V1_CHECKPOINT = "checkpoints/best_mini_gpt_bpe_extended.pt"
V2_CHECKPOINT = "checkpoints/best_mini_gpt_bpe_v2.pt"


# --------------------------------
# 1. Create identical validation windows
# --------------------------------

validation_batches = []

for _ in range(NUM_BATCHES):

    ix = torch.randint(
        0,
        len(val_data) - 128,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        val_data[i.item():i.item() + 128]
        for i in ix
    ])

    y = torch.stack([
        val_data[i.item() + 1:i.item() + 129]
        for i in ix
    ])

    validation_batches.append((x, y))


# --------------------------------
# 2. Load V1
# --------------------------------

v1_checkpoint = torch.load(
    V1_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

v1 = GPTLanguageModel().to(DEVICE)

v1.load_state_dict(v1_checkpoint["model_state_dict"])
v1.eval()


# --------------------------------
# 3. Load V2
# --------------------------------

v2_checkpoint = torch.load(
    V2_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

v2 = GPTLanguageModelV2().to(DEVICE)

v2.load_state_dict(v2_checkpoint["model_state_dict"])
v2.eval()


# --------------------------------
# 4. Evaluate both models
# --------------------------------

v1_losses = []
v2_losses = []

with torch.no_grad():

    for x, y in validation_batches:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        # Compare the same final 64 prediction targets.
        targets = y[:, 64:]

        # V1 receives 64 preceding tokens.
        v1_logits, _ = v1(x[:, 64:])

        v1_loss = F.cross_entropy(
            v1_logits.reshape(-1, 265),
            targets.reshape(-1)
        )

        # V2 receives 128 preceding tokens.
        v2_logits, _ = v2(x)

        v2_loss = F.cross_entropy(
            v2_logits[:, 64:, :].reshape(-1, 265),
            targets.reshape(-1)
        )

        v1_losses.append(v1_loss.item())
        v2_losses.append(v2_loss.item())


# --------------------------------
# 5. Results
# --------------------------------

v1_average = sum(v1_losses) / len(v1_losses)
v2_average = sum(v2_losses) / len(v2_losses)

print("\nMINIGPT V1 vs V2")
print("=" * 50)

print(f"V1 | 64-token context  | Loss: {v1_average:.4f}")
print(f"V2 | 128-token context | Loss: {v2_average:.4f}")

difference = v1_average - v2_average

print("\nLoss improvement:", round(difference, 4))

if difference > 0:
    print("WINNER: V2 - Longer context performs better.")
elif difference < 0:
    print("WINNER: V1 - Shorter context performs better.")
else:
    print("Both models have equal validation loss.")

print("=" * 50)
