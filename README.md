# MiniGPT — Building a GPT Model from Scratch

A small decoder-only Generative Pre-trained Transformer (GPT) implemented using PyTorch, built step by step to understand the fundamentals of modern language models.

This project covers tokenisation, embeddings, positional encoding, causal self-attention, multi-head attention, transformer blocks, training, evaluation and autoregressive text generation.

## Project Objectives

- Understand and implement GPT architecture from scratch.
- Build a custom Byte Pair Encoding (BPE) tokenizer.
- Implement causal self-attention and transformer blocks.
- Train a language model using the Tiny Shakespeare text corpus.
- Experiment with model configurations and training strategies.
- Generate Shakespeare-style text using a trained model.

## Model Architecture

The selected model is a small decoder-only Transformer.

| Component | Configuration |
|---|---:|
| Architecture | Decoder-only GPT |
| Tokenizer | Custom whitespace-aware BPE |
| Vocabulary size | 265 |
| Embedding dimension | 64 |
| Context length | 64 tokens |
| Transformer layers | 2 |
| Attention heads | 4 |
| Head dimension | 16 |
| Feed-forward hidden dimension | 256 |
| Dropout | 0.1 |
| Total parameters | 137,993 |

### Architecture flow

Input Text → BPE Tokenizer → Token Embeddings + Positional Embeddings → Transformer Blocks → Layer Normalisation → Language Modelling Head → Next Token Prediction

## Tokenizer

A custom BPE tokenizer was implemented from scratch.

- Starts with character-level vocabulary.
- Learns frequent adjacent token pairs.
- Applies 200 merge operations.
- Uses whitespace-aware pre-tokenisation.
- Supports encoding, decoding and saving/loading the vocabulary.

This is a custom character-initialised BPE implementation, not the byte-level GPT-2 tokenizer.

## Training

The model was trained on a Tiny Shakespeare text corpus.

Training configuration:
- Training iterations: approximately 10,000
- Batch size: 4
- Context length: 64
- Optimiser: AdamW
- Learning rate: cosine decay
- Dropout: 0.1
- Training device: CPU

### Selected checkpoint

`checkpoints/best_mini_gpt_bpe_extended.pt`

| Metric | Result |
|---|---:|
| Best checkpoint iteration | 9,501 |
| Training loss | 3.1214 |
| Validation loss | 3.1946 |
| Model parameters | 137,993 |

The reported losses are from the training evaluation. A separate fixed-batch comparison also favoured the extended checkpoint over the earlier 5,000-iteration checkpoint.

## Project Structure

```text
miniProject/
├── checkpoints/
│   └── best_mini_gpt_bpe_extended.pt
├── data/
│   ├── input.txt
│   ├── bpe_tokenizer.json
│   └── bpe_metadata.json
├── experiments/
│   ├── attention/
│   ├── character_gpt/
│   ├── bpe_v2/
│   └── comparisons/
├── generation/
│   ├── chat_with_minigpt.py
│   └── generate_bpe.py
├── model/
│   ├── gpt_bpe.py
│   └── transformer_block.py
├── scripts/
├── tokenizer/
│   ├── tokenizer.py
│   └── bpe_tokenizer.py
├── training/
│   ├── train_bpe.py
│   └── resume_train_bpe.py
├── data_loader.py
├── data_loader_bpe.py
├── prepare_data.py
├── prepare_bpe_data.py
├── requirements.txt
└── README.md
```

## Installation

### Requirements

- Python 3.11
- PyTorch
- NumPy
- Matplotlib

Tested environment:
- Python 3.11.9
- PyTorch 2.15.0+cpu
- NumPy 2.4.6
- Windows
- CPU-only execution

### Setup

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd miniProject
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Model

The trained checkpoint and tokenizer are included in the repository.

Start the interactive text generator:

```bash
python generation/chat_with_minigpt.py
```

Enter a prompt such as:

```text
Romeo
```

Type `exit` to close the application.

To run the standalone generation script:

```bash
python generation/generate_bpe.py
```

## Train the Model

To prepare the BPE training and validation data:

```bash
python prepare_bpe_data.py
```

To train the BPE GPT model:

```bash
python training/train_bpe.py
```

To continue training using the resume script:

```bash
python training/resume_train_bpe.py
```

Training is CPU-intensive and may take considerable time on older processors.

## Experiments

The `experiments/` directory preserves earlier learning and comparison work, including:

- Character-level GPT
- Bigram language model
- Token and positional embeddings
- Self-attention and multi-head attention
- Feed-forward networks
- Layer normalisation and residual connections
- Dropout experiments
- BPE V2 with a longer context
- Checkpoint and generation comparisons

These experiments are retained for learning and reproducibility. The selected final model is BPE V1.

## Limitations

This project is an educational, small-scale GPT implementation.

- Generated text is not consistently coherent.
- The model has limited vocabulary and context.
- It is trained on a relatively small text corpus.
- It is not a general-purpose conversational AI model.
- CPU training and inference are relatively slow.

The objective is to understand how GPT-style language models work internally, rather than compete with production-scale LLMs.

## Future Improvements

- Improve tokenizer efficiency.
- Experiment with larger training datasets.
- Evaluate longer context lengths.
- Improve sampling and generation quality.
- Build a lightweight web interface.
- Benchmark training and inference performance.

## Author

**RupenDS**

GitHub: https://github.com/RupenDS

### Training continuation note

The resume-training script requires the intermediate checkpoint
`checkpoints/mini_gpt_bpe.pt`, which is generated by running
`training/train_bpe.py` first.

The final pretrained checkpoint included in this repository is
`best_mini_gpt_bpe_extended.pt`. It is intended for inference
using the interactive generation application.
