
import numpy as np
import torch

# --------------------------------
# 1. Configuration
# --------------------------------

BATCH_SIZE = 4
BLOCK_SIZE = 64


# --------------------------------
# 2. Load BPE datasets
# --------------------------------

train_array = np.load("data/train_bpe.npy")
val_array = np.load("data/val_bpe.npy")


# --------------------------------
# 3. Convert to PyTorch tensors
# --------------------------------

train_data = torch.from_numpy(
    train_array.astype(np.int64)
)

val_data = torch.from_numpy(
    val_array.astype(np.int64)
)


# --------------------------------
# 4. Batch generation
# --------------------------------

def get_batch(
    data,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE
):

    if len(data) <= block_size:
        raise ValueError(
            "Dataset is smaller than context length."
        )

    # Random starting positions
    ix = torch.randint(
        low=0,
        high=len(data) - block_size,
        size=(batch_size,)
    )

    # Input sequences
    x = torch.stack([
        data[i.item():i.item() + block_size]
        for i in ix
    ])

    # Next-token targets
    y = torch.stack([
        data[i.item() + 1:i.item() + block_size + 1]
        for i in ix
    ])

    return x, y


# --------------------------------
# 5. Test data loader
# --------------------------------

if __name__ == "__main__":

    xb, yb = get_batch(train_data)

    print("=" * 45)
    print("MINIGPT BPE DATA LOADER TEST")
    print("=" * 45)

    print("\nTraining dataset size:", len(train_data))
    print("Validation dataset size:", len(val_data))

    print("\nInput shape:", xb.shape)
    print("Target shape:", yb.shape)

    print("\nFirst input token IDs:")
    print(xb[0])

    print("\nFirst target token IDs:")
    print(yb[0])

    # Verify dimensions
    assert xb.shape == (BATCH_SIZE, BLOCK_SIZE)
    assert yb.shape == (BATCH_SIZE, BLOCK_SIZE)

    # Verify shifted targets
    assert torch.equal(
        xb[:, 1:],
        yb[:, :-1]
    )

    print("\nInput-target alignment verified!")

    print("\nBPE data loader test passed!")
