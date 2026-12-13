"""
Single-Head Self-Attention Language Model — Version 4 (Adapted from Andrej Karpathy's 'Let's build GPT')
Video reference (~minute 1:02–1:19): https://www.youtube.com/watch?v=kCc8FmEb1nY

This script upgrades Version 3 (blind equal averaging) to real **Causal Self-Attention** (`Head`):
1. Every token projects its embedding `x` into Query (`q`), Key (`k`), and Value (`v`) vectors.
2. Attention affinities are computed via Scaled Dot-Product Attention: `(q @ k^T) * head_size**-0.5`.
3. Future positions are masked with `-inf` via `tril` so tokens only attend to the past and present.
4. Softmax converts affinities into learned, data-dependent weights that blend the `v` vectors.
"""

import os
import sys
import urllib.request
import torch
import torch.nn as nn
from torch.nn import functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


# =============================================================================
# 1. Configuration & Hyperparameters
# =============================================================================
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
FILE_PATH = "../input.txt" if not os.path.exists("input.txt") and os.path.exists("../input.txt") else "input.txt"
TOKENIZER_PATH = "tokenizer_selfattention.json"

USE_BPE = True      # True = Byte-Level BPE subwords; False = Karpathy's character-level (65 chars)
VOCAB_SIZE = 2000   # Used only when USE_BPE=True (min 258; 1k-4k fits small datasets well)

batch_size = 32     # How many independent sequences will we process in parallel?
block_size = 8      # Maximum context length for predictions
n_embd = 32         # Embedding dimension / number of channels `C`
# Note: Karpathy lowers lr from 1e-2 (Bigram) to 1e-3 once self-attention layers are introduced,
# because deeper networks with dot-product attention become unstable at 1e-2!
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters = 200


# =============================================================================
# 2. Cross-Platform Hardware Acceleration (Mac MPS / Windows & Linux GPUs / CPU)
# I omitted TPUs since they are not very compatible with this training loop
# You can skip this section on your first read, it just handles GPU setup. Jump to Section 5 for Self-Attention.
# =============================================================================
def get_device() -> torch.device:
    """Auto-detect the fastest available GPU across NVIDIA/AMD (CUDA/ROCm), Mac (MPS), Intel (XPU), DirectML, or CPU."""
    if torch.cuda.is_available():
        # Covers NVIDIA GPUs (Windows/Linux/Colab) as well as native AMD ROCm GPUs in PyTorch
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Covers Apple Silicon Macs (M1, M2, M3, M4, etc.) via Metal Performance Shaders
        print("Using device: mps (Apple Silicon Metal GPU)")
        return torch.device("mps")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        # Covers Intel Arc / Client GPUs on Windows and Linux
        print(f"Using device: xpu ({torch.xpu.get_device_name(0)})")
        return torch.device("xpu")

    try:
        # Optional fallback for Windows DirectX 12 consumer GPUs if torch-directml is installed
        import torch_directml
        print("Using device: directml (Windows DirectX 12 GPU)")
        return torch_directml.device()
    except ImportError:
        pass

    print("Using device: cpu")
    if sys.platform == "win32":
        print(
            "Tip for Windows GPU users: plain 'pip install torch' on Windows installs the CPU-only build. "
            "If you have an NVIDIA, AMD, or Intel Arc GPU, grab the GPU command from https://pytorch.org/get-started/locally/"
        )
    return torch.device("cpu")


device = get_device()
torch.manual_seed(1337)


# =============================================================================
# 3. Dataset Download & Tokenization
# =============================================================================
if not os.path.exists(FILE_PATH):
    print(f"Downloading '{FILE_PATH}'...")
    urllib.request.urlretrieve(DATA_URL, FILE_PATH)

with open(FILE_PATH, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))

if USE_BPE:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise ImportError(
            "USE_BPE=True requires the 'tokenizers' library. Run `pip install tokenizers` or set USE_BPE = False."
        ) from exc

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<|endoftext|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([FILE_PATH], trainer)
    tokenizer.save(TOKENIZER_PATH)

    vocab_size = tokenizer.get_vocab_size()
    encode = lambda s: tokenizer.encode(s).ids
    decode = lambda ids: tokenizer.decode(ids)
else:
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    vocab_size = len(chars)
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: "".join([itos[i] for i in ids])

data = torch.tensor(encode(text), dtype=torch.long)
chars_per_token = len(text) / len(data)
print(
    f"Tokenizer: {'Byte-Level BPE' if USE_BPE else 'Character-Level'} | "
    f"Vocab size: {vocab_size} | Compression: {chars_per_token:.2f} chars/token"
)

train_limit = int(0.9 * len(data))
train_data = data[:train_limit]
val_data = data[train_limit:]


# =============================================================================
# 4. Data Loading & Clean Loss Estimation
# =============================================================================
def get_batch(split: str):
    """Sample `batch_size` random chunks of length `block_size` and move them to the active device."""
    data_split = train_data if split == "train" else val_data
    starting_points = torch.randint(0, len(data_split) - block_size, (batch_size,))

    input_batch = torch.stack([data_split[i : i + block_size] for i in starting_points])
    target_batch = torch.stack([data_split[i + 1 : i + block_size + 1] for i in starting_points])

    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    return input_batch, target_batch


@torch.no_grad()
def estimate_loss():
    """Average the loss across `eval_iters` random batches for a clean, low-noise signal on train and val."""
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            input_batch, target_batch = get_batch(split)
            _, loss = model(input_batch, target_batch)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =============================================================================
# 5. Version 4: Single Self-Attention Head & Language Model
# =============================================================================
class Head(nn.Module):
    """One head of causal scaled dot-product self-attention (Karpathy's exact `Head` implementation)."""

    def __init__(self, head_size: int):
        super().__init__()
        # Matrix multiplications (no bias or activation) projecting (B, T, n_embd) -> (B, T, head_size)
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "What do I contain?"
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "What am I looking for?"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "What information do I share if selected?"
        # Lower-triangular mask registered as a non-trainable buffer so `.to(device)` moves it automatically
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, tokens_embedding):
        B, T, C = tokens_embedding.shape
        k = self.key(tokens_embedding)    # (B, T, head_size)
        q = self.query(tokens_embedding)  # (B, T, head_size)

        # Compute attention affinities ("scores"): (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        # Multiply by `head_size ** -0.5` (1 / sqrt(d_k)) — "Scaled" Dot-Product Attention:
        # keeps variance near 1 so softmax doesn't sharpen into one-hot peaks at initialization!
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)

        # Causal mask: prevent tokens from attending to future positions (where tril == 0)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T) -> each row sums to 1.0

        # Perform the weighted aggregation of the values (instead of raw `tokens_embedding`)
        v = self.value(tokens_embedding)  # (B, T, head_size)
        out = wei @ v      # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out


class SelfAttentionLM(nn.Module):

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # Single self-attention head where head_size == n_embd (32) so output stays (B, T, n_embd)
        self.sa_head = Head(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, input_batch, targets=None):
        B, T = input_batch.shape

        tok_emb = self.token_embedding_table(input_batch)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
        tokens_embedding = tok_emb + pos_emb  # (B, T, n_embd)

        # Apply one head of self-attention: tokens now selectively query and aggregate past context!
        tokens_embedding = self.sa_head(tokens_embedding)    # (B, T, n_embd)

        logits = self.lm_head(tokens_embedding)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, input_batch, max_new_tokens: int):
        for _ in range(max_new_tokens):
            cropped_input = input_batch[:, -block_size:]
            logits, _ = self(cropped_input)
            logits = logits[:, -1, :]  # (B, vocab_size)
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)
            # Keep torch.multinomial! Greedy argmax gets stuck in endless repetitive loops ("the the the...");
            # sampling from the learned probability distribution gives natural, non-repetitive text.
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            input_batch = torch.cat((input_batch, next_token), dim=1)  # (B, T+1)

        return input_batch


# =============================================================================
# 6. Training & Generation
# =============================================================================
if __name__ == "__main__":
    model = SelfAttentionLM(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(max_iters):

        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            val_nats_per_char = losses["val"] / chars_per_token
            print(
                f"step {step:5d} | train loss: {losses['train']:.4f} | "
                f"val loss: {losses['val']:.4f} ({val_nats_per_char:.4f} nats/char)"
            )

        input_batch, target_batch = get_batch("train")
        logits, loss = model(input_batch, target_batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()  # Switch to evaluation mode since we are done training and now generating text
    print("\n--- Generated Shakespeare Sample ---")
    start_context = torch.zeros((1, 1), dtype=torch.long, device=device)
    with torch.no_grad():  # Tell PyTorch not to track gradients during generation (saves memory and runs faster)
        generated_ids = model.generate(input_batch=start_context, max_new_tokens=500)[0].tolist()
    print(decode(generated_ids))
