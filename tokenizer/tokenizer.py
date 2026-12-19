
class CharacterTokenizer:

    def __init__(self, text):

        # Step 1: Extract all unique characters
        self.chars = sorted(list(set(text)))

        # Step 2: Create character-to-integer mapping
        self.stoi = {
            ch: idx for idx, ch in enumerate(self.chars)
        }

        # Step 3: Create integer-to-character mapping
        self.itos = {
            idx: ch for idx, ch in enumerate(self.chars)
        }

        # Step 4: Store vocabulary size
        self.vocab_size = len(self.chars)

    def encode(self, text):
        """Convert text into integer token IDs."""

        return [self.stoi[ch] for ch in text]

    def decode(self, tokens):
        """Convert integer token IDs back into text."""

        return ''.join(
            self.itos[token] for token in tokens
        )


if __name__ == "__main__":

    # Load the Shakespeare dataset
    with open("data/input.txt", "r", encoding="utf-8") as file:
        text = file.read()

    # Initialize tokenizer
    tokenizer = CharacterTokenizer(text)

    # Test sentence
    sample_text = "First Citizen:"

    # Encode
    encoded = tokenizer.encode(sample_text)

    # Decode
    decoded = tokenizer.decode(encoded)

    # Display results
    print("=" * 45)
    print("MINIGPT CHARACTER TOKENIZER")
    print("=" * 45)

    print("Original text:", sample_text)
    print("Encoded tokens:", encoded)
    print("Decoded text:", decoded)

    print("\nVocabulary size:", tokenizer.vocab_size)
    print("Unique characters:", tokenizer.chars)

    # Validate
    assert decoded == sample_text

    print("\nTokenizer test passed!")
