
import re
import json

from collections import Counter, defaultdict


class BPETokenizer:

    def __init__(self, vocab, merges):

        self.vocab = vocab
        self.merges = merges

        self.token_to_id = {
            token: idx
            for idx, token in enumerate(vocab)
        }

        self.id_to_token = {
            idx: token
            for idx, token in enumerate(vocab)
        }

        self.vocab_size = len(vocab)


    # --------------------------------
    # 1. Count adjacent token pairs
    # --------------------------------

    @staticmethod
    def get_pair_counts(word_counts):

        pair_counts = Counter()

        for symbols, frequency in word_counts.items():

            for i in range(len(symbols) - 1):

                pair = (
                    symbols[i],
                    symbols[i + 1]
                )

                pair_counts[pair] += frequency

        return pair_counts


    # --------------------------------
    # 2. Merge a selected pair
    # --------------------------------

    @staticmethod
    def merge_pair(word_counts, best_pair):

        merged_word_counts = defaultdict(int)

        left, right = best_pair

        for symbols, frequency in word_counts.items():

            merged_symbols = []

            i = 0

            while i < len(symbols):

                if (
                    i < len(symbols) - 1
                    and symbols[i] == left
                    and symbols[i + 1] == right
                ):

                    merged_symbols.append(left + right)

                    i += 2

                else:

                    merged_symbols.append(symbols[i])

                    i += 1

            merged_word_counts[
                tuple(merged_symbols)
            ] += frequency

        return dict(merged_word_counts)


    # --------------------------------
    # 3. Train BPE
    # --------------------------------

    @classmethod
    def train(cls, text, num_merges=200):

        # Split into whitespace and non-whitespace pieces.
        # This preserves spaces and newline characters.

        pieces = re.findall(r"\s+|\S+", text)

        # Count frequency of each unique piece.

        piece_counts = Counter(
            tuple(piece)
            for piece in pieces
        )

        # Initial vocabulary consists of unique characters.

        vocab = sorted(set(text))

        merges = []

        print("Initial vocabulary size:", len(vocab))

        # Perform iterative BPE merges.

        for step in range(num_merges):

            pair_counts = cls.get_pair_counts(
                piece_counts
            )

            if not pair_counts:
                break

            best_pair, frequency = pair_counts.most_common(1)[0]

            # Merge the most frequent pair.

            piece_counts = cls.merge_pair(
                piece_counts,
                best_pair
            )

            merges.append(best_pair)

            new_token = best_pair[0] + best_pair[1]

            if new_token not in vocab:
                vocab.append(new_token)

            if (step + 1) % 25 == 0:

                print(
                    f"Merge {step + 1}/{num_merges} | "
                    f"Pair: {best_pair} | "
                    f"Frequency: {frequency} | "
                    f"Vocabulary: {len(vocab)}"
                )

        print("\nBPE training completed.")

        return cls(vocab, merges)


    # --------------------------------
    # 4. Encode text
    # --------------------------------

    def encode(self, text):

        pieces = re.findall(r"\s+|\S+", text)

        token_ids = []

        for piece in pieces:

            symbols = list(piece)

            # Apply learned merges in training order.

            for left, right in self.merges:

                merged_symbols = []

                i = 0

                while i < len(symbols):

                    if (
                        i < len(symbols) - 1
                        and symbols[i] == left
                        and symbols[i + 1] == right
                    ):

                        merged_symbols.append(left + right)

                        i += 2

                    else:

                        merged_symbols.append(symbols[i])

                        i += 1

                symbols = merged_symbols

            for symbol in symbols:

                if symbol not in self.token_to_id:
                    raise ValueError(
                        f"Unknown token: {symbol!r}"
                    )

                token_ids.append(
                    self.token_to_id[symbol]
                )

        return token_ids


    # --------------------------------
    # 5. Decode token IDs
    # --------------------------------

    def decode(self, token_ids):

        return "".join(
            self.id_to_token[token_id]
            for token_id in token_ids
        )


    # --------------------------------
    # 6. Save tokenizer
    # --------------------------------

    def save(self, path):

        tokenizer_data = {
            "vocab": self.vocab,
            "merges": self.merges
        }

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                tokenizer_data,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("Tokenizer saved:", path)


    # --------------------------------
    # 7. Load tokenizer
    # --------------------------------

    @classmethod
    def load(cls, path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            tokenizer_data = json.load(file)

        merges = [
            tuple(pair)
            for pair in tokenizer_data["merges"]
        ]

        return cls(
            tokenizer_data["vocab"],
            merges
        )


# --------------------------------
# 8. Execute BPE training
# --------------------------------

if __name__ == "__main__":

    with open(
        "data/input.txt",
        "r",
        encoding="utf-8"
    ) as file:

        text = file.read()

    # Keep the same 90/10 split as our existing project.
    split_index = int(0.90 * len(text))

    train_text = text[:split_index]

    # Train tokenizer only on training text.
    tokenizer = BPETokenizer.train(
        train_text,
        num_merges=200
    )

    # Save the learned tokenizer.
    tokenizer.save(
        "data/bpe_tokenizer.json"
    )

    # Test encoding and decoding.
    sample_text = "First Citizen:\nROMEO:"

    encoded = tokenizer.encode(sample_text)

    decoded = tokenizer.decode(encoded)

    print("\n" + "=" * 45)
    print("MINIGPT BPE TOKENIZER")
    print("=" * 45)

    print("Original text:", repr(sample_text))

    print("Encoded tokens:", encoded)

    print("Decoded text:", repr(decoded))

    print("Vocabulary size:", tokenizer.vocab_size)

    print("Original character count:", len(sample_text))

    print("BPE token count:", len(encoded))

    # Validate exact reconstruction.
    assert decoded == sample_text

    # Validate save/load compatibility.
    loaded_tokenizer = BPETokenizer.load(
        "data/bpe_tokenizer.json"
    )

    assert loaded_tokenizer.decode(
        loaded_tokenizer.encode(sample_text)
    ) == sample_text

    print("\nEncoding/decoding test passed!")

    print("Save/load test passed!")
