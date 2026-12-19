
import numpy as np
import torch
import json


# ----------------------------------------
# 1. Configuration
# ----------------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64


# ----------------------------------------
# 2. Load datasets
# ----------------------------------------

train_array = np.load("data/train.npy")
val_array = np.load("data/val.npy")

# Convert NumPy arrays into PyTorch tensors.
# int64 is required for embedding indices and
# classification targets later.

train_data = torch.from_numpy(
    train_array.astype(np.int64)
)

val_data = torch.from_numpy(
    val_array.astype(np.int64)
)


# ----------------------------------------
# 3. Load vocabulary
# ----------------------------------------

with open("data/vocab.json", "r", encoding="utf-8") as file:
    chars = json.load(file)


# ----------------------------------------
# 4. Batch generation function
# ----------------------------------------

def get_batch(data, batch_size=BATCH_SIZE,
              block_size=BLOCK_SIZE):

    if len(data) <= block_size:
        raise ValueError("Dataset is smaller than context length.")

    # Generate random starting positions
    ix = torch.randint(
        low=0,
        high=len(data) - block_size,
        size=(batch_size,)
    )

    # Create input sequences (X)
    x = torch.stack([
        data[i.item():i.item() + block_size]
        for i in ix
    ])

    # Create target sequences (Y)
    # Targets are shifted by one position
    y = torch.stack([
        data[i.item() + 1:i.item() + block_size + 1]
        for i in ix
    ])

    return x, y


# ----------------------------------------
# 5. Test batch generation
# ----------------------------------------

if __name__ == "__main__":

    xb, yb = get_batch(train_data)

    print("=" * 45)
    print("MINIGPT DATA LOADER TEST")
    print("=" * 45)

    print("\nTraining dataset size:", len(train_data))
    print("Validation dataset size:", len(val_data))

    print("\nInput shape:", xb.shape)
    print("Target shape:", yb.shape)

    print("\nFirst input sequence:")
    print(xb[0])

    print("\nFirst target sequence:")
    print(yb[0])

    # Decode first input sequence for readability
    decoded_input = ''.join(
        chars[token.item()] for token in xb[0]
    )

    print("\nDecoded input sequence:")
    print(repr(decoded_input))

    # Verify shapes
    assert xb.shape == (BATCH_SIZE, BLOCK_SIZE)
    assert yb.shape == (BATCH_SIZE, BLOCK_SIZE)

    # Verify next-token alignment
    assert torch.equal(xb[:, 1:], yb[:, :-1])

    print("\nInput-target alignment verified!")

    print("\nData loader test passed!")
