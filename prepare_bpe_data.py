
import numpy as np
import json

from tokenizer.bpe_tokenizer import BPETokenizer

# --------------------------------
# 1. Load original dataset
# --------------------------------

with open(
    "data/input.txt",
    "r",
    encoding="utf-8"
) as file:

    text = file.read()

print("Total characters:", len(text))


# --------------------------------
# 2. Split original text
# --------------------------------

split_index = int(0.90 * len(text))

train_text = text[:split_index]
val_text = text[split_index:]

print("Training characters:", len(train_text))
print("Validation characters:", len(val_text))


# --------------------------------
# 3. Load trained BPE tokenizer
# --------------------------------

tokenizer = BPETokenizer.load(
    "data/bpe_tokenizer.json"
)

print("BPE vocabulary size:", tokenizer.vocab_size)


# --------------------------------
# 4. Encode datasets separately
# --------------------------------

train_tokens = tokenizer.encode(train_text)
val_tokens = tokenizer.encode(val_text)

print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))


# --------------------------------
# 5. Check token IDs
# --------------------------------

assert min(train_tokens) >= 0
assert min(val_tokens) >= 0

assert max(train_tokens) < tokenizer.vocab_size
assert max(val_tokens) < tokenizer.vocab_size


# --------------------------------
# 6. Verify decoding
# --------------------------------

assert tokenizer.decode(train_tokens) == train_text
assert tokenizer.decode(val_tokens) == val_text

print("Dataset reconstruction verified!")


# --------------------------------
# 7. Convert to NumPy arrays
# --------------------------------

train_array = np.array(
    train_tokens,
    dtype=np.int64
)

val_array = np.array(
    val_tokens,
    dtype=np.int64
)


# --------------------------------
# 8. Save BPE datasets
# --------------------------------

np.save(
    "data/train_bpe.npy",
    train_array
)

np.save(
    "data/val_bpe.npy",
    val_array
)


# --------------------------------
# 9. Save metadata
# --------------------------------

metadata = {
    "tokenizer_type": "BPE",
    "vocab_size": tokenizer.vocab_size,
    "num_merges": len(tokenizer.merges),
    "train_tokens": len(train_tokens),
    "validation_tokens": len(val_tokens),
    "original_characters": len(text),
    "split_ratio": 0.90
}

with open(
    "data/bpe_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# --------------------------------
# 10. Display results
# --------------------------------

print("\n" + "=" * 45)
print("BPE DATASET PREPARATION COMPLETE")
print("=" * 45)

print("Vocabulary size:", tokenizer.vocab_size)
print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))

print("\nGenerated files:")
print("data/train_bpe.npy")
print("data/val_bpe.npy")
print("data/bpe_metadata.json")

print("\nBPE dataset preparation successful!")
