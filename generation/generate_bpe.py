import os
import sys
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.append(PROJECT_ROOT)

from model.gpt_bpe import GPTLanguageModel
from tokenizer.bpe_tokenizer import BPETokenizer


# --------------------------------
# 1. Configuration
# --------------------------------

DEVICE = "cpu"

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT, "checkpoints", "best_mini_gpt_bpe_extended.pt"
)

TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "data", "bpe_tokenizer.json")

PROMPT = "ROMEO:"

MAX_NEW_TOKENS = 300
TEMPERATURE = 0.8
TOP_K = 20

torch.manual_seed(42)


# --------------------------------
# 2. Load tokenizer
# --------------------------------

tokenizer = BPETokenizer.load(TOKENIZER_PATH)


# --------------------------------
# 3. Load trained model
# --------------------------------

model = GPTLanguageModel().to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("=" * 55)
print("MINIGPT BPE TEXT GENERATION")
print("=" * 55)

print("Checkpoint:", CHECKPOINT_PATH)
print("Training iteration:", checkpoint["iterations"])
print("Validation loss:", checkpoint["val_loss"])
print("Vocabulary size:", tokenizer.vocab_size)


# --------------------------------
# 4. Encode prompt
# --------------------------------

prompt_tokens = tokenizer.encode(PROMPT)

context = torch.tensor([prompt_tokens], dtype=torch.long, device=DEVICE)


# --------------------------------
# 5. Generate text
# --------------------------------

with torch.no_grad():
    generated_tokens = model.generate(
        context, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_k=TOP_K
    )


# --------------------------------
# 6. Decode generated tokens
# --------------------------------

generated_text = tokenizer.decode(generated_tokens[0].tolist())


# --------------------------------
# 7. Display and save output
# --------------------------------

print("\nGenerated text:\n")
print(generated_text)

output_path = os.path.join(PROJECT_ROOT, "generation", "bpe_generated_extended_output.txt")

with open(output_path, "w", encoding="utf-8") as file:
    file.write(generated_text)

print("\nGenerated output saved to:")
print(output_path)
