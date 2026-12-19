import torch
import json
import os
import sys

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")

sys.path.append(PROJECT_ROOT)
sys.path.append(MODEL_DIR)

from gpt import GPTLanguageModel


# Configuration
DEVICE = "cpu"
MAX_NEW_TOKENS = 300

CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "best_mini_gpt_cosine.pt")

VOCAB_PATH = os.path.join(PROJECT_ROOT, "data", "vocab.json")


# Load vocabulary
with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    chars = json.load(file)

stoi = {ch: idx for idx, ch in enumerate(chars)}
itos = {idx: ch for idx, ch in enumerate(chars)}


def encode(text):
    return [stoi[ch] for ch in text]


def decode(tokens):
    return "".join(itos[token] for token in tokens)


# Initialize model
model = GPTLanguageModel().to(DEVICE)

# Load trained checkpoint
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Trained GPT checkpoint loaded successfully!")


# Different generation strategies

settings = [
    {"temperature": 0.3, "top_k": 5},
    {"temperature": 0.8, "top_k": 10},
    {"temperature": 1.0, "top_k": None},
]

for setting in settings:
    context = torch.tensor([encode("ROMEO:")], dtype=torch.long, device=DEVICE)

    generated_tokens = model.generate(
        context,
        max_new_tokens=200,
        temperature=setting["temperature"],
        top_k=setting["top_k"],
    )

    generated_text = decode(generated_tokens[0].tolist())

    print("\n" + "=" * 60)

    print(f"Temperature: {setting['temperature']} | Top-k: {setting['top_k']}")

    print("=" * 60)

    print(generated_text)
