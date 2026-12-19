
import torch

from model.gpt_bpe import GPTLanguageModel
from model.gpt_bpe_v2 import GPTLanguageModelV2
from tokenizer.bpe_tokenizer import BPETokenizer

torch.set_num_threads(2)

DEVICE = "cpu"

TOKENIZER_PATH = "data/bpe_tokenizer.json"

V1_PATH = "checkpoints/best_mini_gpt_bpe_extended.pt"
V2_PATH = "checkpoints/best_mini_gpt_bpe_v2.pt"

PROMPT = "ROMEO:"

MAX_NEW_TOKENS = 300
TEMPERATURE = 0.8
TOP_K = 20

tokenizer = BPETokenizer.load(TOKENIZER_PATH)

prompt_tokens = tokenizer.encode(PROMPT)

context = torch.tensor(
    [prompt_tokens],
    dtype=torch.long,
    device=DEVICE
)


def generate_sample(model_class, checkpoint_path, seed):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = model_class().to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    torch.manual_seed(seed)

    with torch.no_grad():
        generated = model.generate(
            context.clone(),
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K
        )

    return tokenizer.decode(generated[0].tolist())


v1_text = generate_sample(
    GPTLanguageModel,
    V1_PATH,
    42
)

v2_text = generate_sample(
    GPTLanguageModelV2,
    V2_PATH,
    42
)

print("\n" + "=" * 60)
print("MINIGPT V1 GENERATED TEXT")
print("=" * 60)
print(v1_text)

print("\n" + "=" * 60)
print("MINIGPT V2 GENERATED TEXT")
print("=" * 60)
print(v2_text)

with open(
    "generation/v1_v2_comparison.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("MINIGPT V1\n\n")
    file.write(v1_text)

    file.write("\n\n" + "=" * 60 + "\n\n")

    file.write("MINIGPT V2\n\n")
    file.write(v2_text)

print("\nComparison saved to generation/v1_v2_comparison.txt")
