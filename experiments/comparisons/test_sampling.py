
import os
import sys
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.append(PROJECT_ROOT)

from model.gpt_bpe import GPTLanguageModel
from tokenizer.bpe_tokenizer import BPETokenizer

torch.set_num_threads(2)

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

tokenizer = BPETokenizer.load(TOKENIZER_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = GPTLanguageModel().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = "ROMEO:"

prompt_tokens = tokenizer.encode(prompt)

context = torch.tensor(
    [prompt_tokens],
    dtype=torch.long,
    device=DEVICE
)

settings = [
    ("A - Conservative", 0.65, 10),
    ("B - Balanced", 0.80, 20),
    ("C - Creative", 0.95, 30)
]

with torch.no_grad():

    for index, (name, temperature, top_k) in enumerate(settings):

        torch.manual_seed(42)

        generated = model.generate(
            context.clone(),
            max_new_tokens=300,
            temperature=temperature,
            top_k=top_k
        )

        generated_text = tokenizer.decode(
            generated[0].tolist()
        )

        print("\n" + "=" * 60)
        print(name)
        print("Temperature:", temperature)
        print("Top-k:", top_k)
        print("=" * 60)

        print(generated_text)

        output_path = os.path.join(
            PROJECT_ROOT,
            "generation",
            f"sampling_{index + 1}.txt"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(generated_text)

print("\nAll sampling tests completed.")
