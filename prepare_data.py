
import numpy as np
import json

from tokenizer.tokenizer import CharacterTokenizer

# --------------------------------
# 1. Load the complete dataset
# --------------------------------

with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Total characters:", len(text))


# --------------------------------
# 2. Initialize tokenizer
# --------------------------------

tokenizer = CharacterTokenizer(text)

print("Vocabulary size:", tokenizer.vocab_size)


# --------------------------------
# 3. Encode complete dataset
# --------------------------------

encoded_text = tokenizer.encode(text)

print("Total tokens:", len(encoded_text))


# --------------------------------
# 4. Split into train and validation
# --------------------------------

split_index = int(0.90 * len(encoded_text))

train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]


# --------------------------------
# 5. Convert to NumPy arrays
# --------------------------------

train_data = np.array(train_data, dtype=np.uint16)
val_data = np.array(val_data, dtype=np.uint16)


# --------------------------------
# 6. Save datasets
# --------------------------------

np.save("data/train.npy", train_data)
np.save("data/val.npy", val_data)


# --------------------------------
# 7. Save vocabulary
# --------------------------------

with open("data/vocab.json", "w", encoding="utf-8") as file:
    json.dump(tokenizer.chars, file, ensure_ascii=False, indent=2)


# --------------------------------
# 8. Display results
# --------------------------------

print("\n" + "=" * 40)
print("DATASET PREPARATION COMPLETE")
print("=" * 40)

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))
print("Vocabulary size:", tokenizer.vocab_size)

print("\nTraining data shape:", train_data.shape)
print("Validation data shape:", val_data.shape)

print("\nFiles generated:")
print("data/train.npy")
print("data/val.npy")
print("data/vocab.json")
