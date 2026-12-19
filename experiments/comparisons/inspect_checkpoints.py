
import torch

checkpoint_files = [
    "checkpoints/best_mini_gpt_bpe.pt",
    "checkpoints/best_mini_gpt_bpe_extended.pt"
]

for file_path in checkpoint_files:
    print("\n" + "=" * 60)
    print("Checkpoint:", file_path)

    checkpoint = torch.load(
        file_path,
        map_location="cpu",
        weights_only=False
    )

    print("Object type:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Available keys:", list(checkpoint.keys()))

        for key, value in checkpoint.items():
            if isinstance(value, (int, float, str)):
                print(f"{key}: {value}")
