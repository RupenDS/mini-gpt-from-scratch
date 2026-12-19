import os
import sys
import json
import torch

# --------------------------------
# 1. Project imports
# --------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.append(PROJECT_ROOT)

from model.gpt import GPTLanguageModel

# --------------------------------
# 2. Configuration
# --------------------------------

DEVICE = "cpu"

CHECKPOINTS = {
    "Best Cosine": "checkpoints/best_mini_gpt_cosine.pt",
    "Best Dropout": "checkpoints/best_mini_gpt_dropout.pt",
}

TEMPERATURE = 0.8
TOP_K = 10
MAX_NEW_TOKENS = 500

PROMPT = "ROMEO:"

# --------------------------------
# 3. Load vocabulary
# --------------------------------

with open("data/vocab.json", "r", encoding="utf-8") as file:
    chars = json.load(file)

stoi = {ch: idx for idx, ch in enumerate(chars)}

itos = {idx: ch for idx, ch in enumerate(chars)}


def encode(text):
    return [stoi[ch] for ch in text]


def decode(tokens):
    return "".join(itos[token] for token in tokens)


# --------------------------------
# 4. Generate text
# --------------------------------


def generate_text(model):
    model.eval()

    context = torch.tensor([encode(PROMPT)], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        generated = model.generate(
            context, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_k=TOP_K
        )

    return decode(generated[0].tolist())


# --------------------------------
# 5. Compare checkpoints
# --------------------------------

torch.manual_seed(42)

model = GPTLanguageModel().to(DEVICE)

for model_name, checkpoint_path in CHECKPOINTS.items():
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])

    output = generate_text(model)

    print("\n" + "=" * 65)
    print(model_name)
    print("=" * 65)

    print(output)

    # Save generated output for later inspection
    output_file = (
        "checkpoints/" + model_name.lower().replace(" ", "_") + "_generation.txt"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(output)

    print("\nSaved:", output_file)

print("\nGeneration comparison completed.")
