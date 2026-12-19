
import os
import sys
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from model.gpt_bpe import GPTLanguageModel
from tokenizer.bpe_tokenizer import BPETokenizer


# Configuration
DEVICE = "cpu"

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "best_mini_gpt_bpe_extended.pt"
)

TOKENIZER_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "bpe_tokenizer.json"
)

MAX_NEW_TOKENS = 300
TEMPERATURE = 0.95
TOP_K = 30

torch.set_num_threads(2)


# Load tokenizer
tokenizer = BPETokenizer.load(TOKENIZER_PATH)


# Load trained model
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = GPTLanguageModel().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


print("\n" + "=" * 55)
print("          MINIGPT - SHAKESPEARE TEXT GENERATOR")
print("=" * 55)

print("Model: MiniGPT BPE V1")
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Context length: 64 tokens")
print("Training iteration:", checkpoint["iterations"])
print("\nEnter a prompt to generate text.")
print("Type 'exit' to close the application.")


# Interactive generation loop
while True:

    print("\n" + "-" * 55)

    prompt = input("Enter your prompt: ").strip()

    if prompt.lower() == "exit":
        print("\nClosing MiniGPT. Goodbye!")
        break

    if not prompt:
        print("Please enter a valid prompt.")
        continue

    prompt_tokens = tokenizer.encode(prompt)

    context = torch.tensor(
        [prompt_tokens],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():

        generated_tokens = model.generate(
            context,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K
        )

    generated_text = tokenizer.decode(
        generated_tokens[0].tolist()
    )

    print("\nGenerated text:\n")
    print(generated_text)

    save_choice = input(
        "\nSave this output? (y/n): "
    ).strip().lower()

    if save_choice == "y":

        output_dir = os.path.join(
            PROJECT_ROOT,
            "generation",
            "outputs"
        )

        os.makedirs(output_dir, exist_ok=True)

        filename = os.path.join(
            output_dir,
            "generated_text.txt"
        )

        with open(
            filename,
            "a",
            encoding="utf-8"
        ) as file:

            file.write("\n\n" + generated_text)

        print("Output saved:", filename)
