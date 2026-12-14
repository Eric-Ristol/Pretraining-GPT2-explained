"""
Full Decoder-Only GPT Language Model — Multi-Head Self-Attention & Transformer Blocks
Adapted from Andrej Karpathy's 'Let's build GPT' (~minute 1:19–end): https://www.youtube.com/watch?v=kCc8FmEb1nY

This script upgrades Version 4 (single-head self-attention) into the complete GPT Transformer architecture:
1. Multi-Head Self-Attention (`MultiHeadAttention`): runs `n_head` parallel attention heads, concatenates
   their outputs, and blends them via a linear projection (`self.proj`) + dropout.
2. Position-Wise Feed-Forward Network (`FeedForward`): expands each token's representation `n_embd -> 4*n_embd -> n_embd`
   with a ReLU non-linearity so tokens can "think about" the context they gathered from attention.
3. Transformer `Block` with Pre-LayerNorm & Residual Connections (`x = x + sublayer(ln(x))`): keeps gradients flowing
   cleanly across deep stacks (`n_layer = 6`) without vanishing or exploding.
4. Weight Initialization (`_init_weights`): initializes Linear/Embedding weights with `std=0.02` (GPT-2 style).
5. Cross-platform GPU support (`cuda`, Apple Silicon `mps`, `xpu`, `directml`, `cpu`), BPE/char toggle with
   `tokenizer.json` caching, and normalized `nats/char` evaluation.
"""

import contextlib
import gc
import os
import time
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

#General settings
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
FILE_PATH = "input.txt"
TOKENIZER_PATH = "tokenizer_gpt2.json"
torch.manual_seed(1337)

# My added parameters
USE_BPE = True      # True = Byte-Level BPE subwords; False = Karpathy's character-level (65 chars)
VOCAB_SIZE = 2000   # Used only when USE_BPE=True (min 258; 1k-4k fits small datasets well)
CHECKPOINT_PATH = "best_gpt.pt"
TRAIN_MODEL = True  # Set to False to skip training and just generate from an existing best_gpt.pt
CAP_BATCH_SIZE = True  # True: cap at batch_size (64) so every GPU matches Karpathy's exact training results. False: let fast GPUs go >64 (faster, but results will vary because each step sees more tokens, gradients change, and lr/max_iters/eval_interval were tuned for 64)
patience = 3  # Stop early if val loss fails to improve for 3 eval checks in a row
min_gain = 0.08  # Stop if doubling batch_size gives < 8% speedup. Ideal range 0.05-0.1

# Karpathy's full GPT hyperparameters
batch_size = 64     # How many independent sequences will we process in parallel? Aalways in powers of 2. Dont worry about this value because it will get adjusted depending on your device
micro_batch_size = batch_size  # Benchmarked for your GPU; gradient accumulation fills the gap up to batch_size
block_size = 256    # Also known as context window
max_iters = 5000    # training cycles
eval_interval = 500
learning_rate = 3e-4  # Set for 6 Transformer blocks, decrease if more blocks
eval_iters = 200
n_embd = 384        # Embedding dimension.
                    # n_embed represents the biggest lever to increase or decrease the model size
n_head = 6          # Number of parallel self-attention heads per block
# head_size = n_embd // n_head = 64, which is ideal. These should follow powers of 2
n_layer = 6         # Number of stacked Transformer blocks (GPT-1 has 12)
dropout = 0.2       # Randomly zeroes 20% of connections in the NN during training to prevent overfitting


# =============================================================================
# 2. Cross-Platform Hardware Acceleration (Mac MPS / Windows & Linux GPUs / CPU)
# I omitted TPUs since they are not very compatible with this training loop
# You can skip this section on your first read, it just handles GPU setup and batch benchmarking. Jump to Section 3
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

# Use bfloat16 mixed precision on newer CUDA GPUs (L4, A100, RTX 30+) for faster training and less VRAM.
# Checking capability >= 8 avoids turning it on for older GPUs like Colab's T4, where bf16 is slower than fp32.
use_bf16 = device.type == "cuda" and (
    torch.version.hip is not None or torch.cuda.get_device_capability()[0] >= 8
)
# nullcontext() is just a "do nothing" placeholder so `with amp_ctx():` works cleanly on Mac/CPU/older GPUs
amp_ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

def _sync_device():
    """Wait for GPU operations to finish so our timer is accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()

def find_optimal_batch_size(
    model,
    candidates=(2, 4, 8, 16, 32, 64, 128, 256),
    warmup=3,
    steps=10,
):
    """Benchmark micro-batch sizes that divide `batch_size` cleanly and return the fastest one before saturation or OOM."""
    # Keep sizes <= batch_size dividing batch_size evenly so gradient accumulation stays exact;
    # if CAP_BATCH_SIZE=False, also allow larger sizes (128, 256) on high-end GPUs
    if CAP_BATCH_SIZE:
        valid_candidates = [bs for bs in candidates if bs <= batch_size and batch_size % bs == 0] or [1]
    else:
        valid_candidates = [bs for bs in candidates if bs > batch_size or batch_size % bs == 0] or [1]

    if device.type == "cpu":
        cpu_bs = max((bs for bs in valid_candidates if bs <= 16), default=1)
        print(f"\nSkipping GPU batch_size benchmark on CPU. Selected micro_batch_size: {cpu_bs}\n")
        return cpu_bs

    model.train()
    best_bs = valid_candidates[0]
    best_tps = 0.0
    oom_error = getattr(torch, "OutOfMemoryError", None)
    oom_types = (oom_error,) if oom_error is not None else ()

    print("\n--- Benchmarking micro_batch_size ---")
    for bs in valid_candidates:
        x = y = loss = None
        try:
            # Generate a dummy batch of the right shape on the active device
            idx = torch.randint(0, len(train_data) - block_size, (bs,))
            x = torch.stack([train_data[i : i + block_size] for i in idx]).to(device)
            y = torch.stack([train_data[i + 1 : i + block_size + 1] for i in idx]).to(device)

            # Warmup steps (lets GPU allocate memory & compile kernels)
            for _ in range(warmup):
                model.zero_grad(set_to_none=True)
                with amp_ctx():  # Same precision as training so VRAM and speed match
                    _, loss = model(x, y)
                loss.backward()
            if device.type not in ("cuda", "mps", "xpu"):
                _ = loss.item()
            _sync_device()

            # Timed steps
            t0 = time.perf_counter()
            for _ in range(steps):
                model.zero_grad(set_to_none=True)
                with amp_ctx():
                    _, loss = model(x, y)
                loss.backward()
            if device.type not in ("cuda", "mps", "xpu"):
                _ = loss.item()
            _sync_device()
            elapsed = time.perf_counter() - t0

            tps = (bs * block_size * steps) / elapsed
            print(f"batch_size={bs:3d} | {tps:9,.0f} tokens/sec")

            # Clean up gradients and free temporary batch memory
            model.zero_grad(set_to_none=True)
            del x, y, loss

            # Keep going only if we got a meaningful speedup
            if best_tps == 0.0 or tps > best_tps * (1 + min_gain):
                best_tps = tps
                best_bs = bs
            else:
                print(f"-> Plateau reached (<{int(min_gain*100)}% gain). Stopping.")
                break

        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = isinstance(e, oom_types) or any(
                k in msg for k in ("out of memory", "invalid buffer size", "not enough memory", "failed to allocate")
            )
            if is_oom:
                print(f"batch_size={bs:3d} | Out of Memory! Stopping.")
                model.zero_grad(set_to_none=True)
                del x, y, loss
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()
                elif device.type == "xpu":
                    torch.xpu.empty_cache()
                if best_tps == 0.0:
                    best_bs = 1
                break
            raise  # Re-raise if it's a different error

    print(f"Selected micro_batch_size: {best_bs}\n")
    return best_bs


# =============================================================================
# 3. Dataset Download & Tokenization (with Cached BPE Tokenizer)
# =============================================================================
# Download the Tiny Shakespeare dataset automatically the first time you run the script
if not os.path.exists(FILE_PATH):
    print(f"Downloading '{FILE_PATH}'...")
    urllib.request.urlretrieve(DATA_URL, FILE_PATH)

# Load the entire text file into one big Python string in memory
with open(FILE_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# Find every unique character in the dataset and sort them (only needed if USE_BPE=False)
chars = sorted(set(text))

# Neural networks can't read raw text—they only understand numbers.
# A tokenizer translates text <-> lists of integer IDs. Here we support two modes:
#   1) Byte-Level BPE (GPT-2 style): groups frequent letter combos into subword chunks (e.g. "ing", "the")
#   2) Character-Level (Karpathy's original): maps every single character to its own ID
if USE_BPE:
    # Only import Hugging Face's `tokenizers` library when BPE is turned on, and give a clear fix if it's missing
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise ImportError(
            "USE_BPE=True requires the 'tokenizers' library. Run `pip install tokenizers` or set USE_BPE = False."
        ) from exc

    # Reuse saved tokenizer.json if it already exists AND matches our current VOCAB_SIZE
    # (prevents retraining BPE on every launch, while still retraining if you change VOCAB_SIZE)
    tokenizer = None
    if os.path.exists(TOKENIZER_PATH):
        cached = Tokenizer.from_file(TOKENIZER_PATH)
        if cached.get_vocab_size() == VOCAB_SIZE:
            tokenizer = cached
            print(f"Loaded cached BPE tokenizer from '{TOKENIZER_PATH}'")

    if tokenizer is None:
        # Start an empty BPE model that will learn which byte pairs appear together most often
        tokenizer = Tokenizer(models.BPE())
        # ByteLevel splits text into raw UTF-8 bytes so the tokenizer NEVER crashes on unknown characters/symbols (just like GPT-2)
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()  # Reverses ByteLevel encoding back into clean, readable text

        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            special_tokens=["<|endoftext|>", "<|pad|>"],  # Reserved control tokens that never get split apart
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # Guarantees all 256 base bytes exist from the start so any string can be encoded
        )
        tokenizer.train([FILE_PATH], trainer)  # Scan input.txt and learn the most useful subword merges
        tokenizer.save(TOKENIZER_PATH)         # Cache the trained vocab to disk for future runs
        print(f"Trained and saved BPE tokenizer to '{TOKENIZER_PATH}'")

    vocab_size = tokenizer.get_vocab_size()
    # Wrap encode/decode in simple 1-line lambda functions so both BPE and char-level work identically in the rest of the script
    encode = lambda s: tokenizer.encode(s).ids       # string -> list of token IDs (e.g. "hi" -> [412])
    decode = lambda ids: tokenizer.decode(ids)       # list of token IDs -> string (e.g. [412] -> "hi")
else:  # Karpathy's character-wise encoder
    # Build two lookup dictionaries: stoi ("string-to-int") and itos ("int-to-string")
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    vocab_size = len(chars)
    encode = lambda s: [stoi[c] for c in s]          # Turn every character into its integer ID
    decode = lambda ids: "".join([itos[i] for i in ids])  # Turn integer IDs back into characters and glue them together

# Convert the entire dataset into one giant 1D PyTorch tensor of token IDs.
# dtype=torch.long (64-bit integers) is strictly required by PyTorch's nn.Embedding and F.cross_entropy
data = torch.tensor(encode(text), dtype=torch.long)

# Average characters packed into each token (~3-4 for BPE, 1.00 for char-level).
# We divide val loss by this later to get `nats/char` so we can fairly compare BPE vs. char-level runs
chars_per_token = len(text) / len(data)
print(
    f"Tokenizer: {'Byte-Level BPE' if USE_BPE else 'Character-Level'} | "
    f"Vocab size: {vocab_size} | Compression: {chars_per_token:.2f} chars/token"
)

# Classic 90% / 10% train-validation split:
# The model learns from train_data, and we test it on unseen val_data to catch overfitting (memorization)
train_limit = int(0.9 * len(data))
train_data = data[:train_limit]
val_data = data[train_limit:]



# =============================================================================
# 4. Data Loading & Clean Loss Estimation
# =============================================================================
def get_batch(split: str):
    """Sample `batch_size` random chunks of length `block_size` and move them to the active device.
        This is a basic implementation where there is plenty of room for improvement
    """
    data_split = train_data if split == "train" else val_data
    starting_points = torch.randint(0, len(data_split) - block_size, (micro_batch_size,))

    input_batch = torch.stack([data_split[i : i + block_size] for i in starting_points])
    target_batch = torch.stack([data_split[i + 1 : i + block_size + 1] for i in starting_points]) # just creates an offset of 1 token ahead

    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    return input_batch, target_batch


@torch.no_grad() # prevents autograd from preaparing for loss.backward()
def estimate_loss():
    """Average the loss across `eval_iters` random batches for a clean, low-noise signal on train and val."""
    out = {}
    # Crucial now that we have Dropout: .eval() disables dropout during validation so loss isn't artificially noisy
    model.eval() # Now the model doesn't do the dropout since it is not training
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            input_batch, target_batch = get_batch(split)
            with amp_ctx():
                _, loss = model(input_batch, target_batch)
            losses[k] = loss.item()  # Transforms the loss from a tensor to a float and stores it in the losses tensor
        out[split] = losses.mean().item()
    model.train() # this line just makes the model beahve again like when it is training using the dropout
    return out


# =============================================================================
# 5. Full Transformer GPT Architecture (Head -> MultiHead -> FeedForward -> Block -> GPT)
# =============================================================================
class Head(nn.Module):
    """One head of causal scaled dot-product self-attention."""

    def __init__(self, head_size: int):
        super().__init__()
        # Matrix multiplications (no bias or activation) projecting (B, T, n_embd) -> (B, T, head_size)
        #This representation contraction is necessary to make the heads concatenate back to the n_embed size afterwards
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "What do I contain?"
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "What am I looking for?"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "What information do I share if selected?"
        # These 3 matrices can be expressed as a single fused nn.Linear(n_embd, 3 * head_size, bias=False) for faster GPU execution
        # Lower-triangular mask registered as a non-trainable buffer so `.to(device)` moves it automatically
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))  # Triangular lower mask, it's better to use this way bc it's a 1-liner and allows PyTorch to work better with it
        # Attention dropout randomly drops some token-to-token links during training for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens_embedding):
        # Input: (B, T, n_embd) -> Output: (B, T, head_size)
        B, T, C = tokens_embedding.shape
        k = self.key(tokens_embedding)    # (B, T, head_size)
        q = self.query(tokens_embedding)  # (B, T, head_size)

        # q(B, T, head_size) @ k(B, head_size, T) ---> (B, T, T)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # Divide by sqrt(head_size) to keep the attention scores smaller, which is better for softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        # The slicing only matters when the model generates, but for training it wouldn't be strictly necessary
        # Full self.tril (256 × 256)          Sliced & masked (3 × 3)
        # ┌───────────────────────┐           ┌────────────────┐
        # │ 1 0 0 │ 0 0 ... 0     │           │ 1   -inf  -inf │
        # │ 1 1 0 │ 0 0 ... 0     │   ──▶     │ 1     1   -inf │
        # │ 1 1 1 │ 0 0 ... 0     │           │ 1     1      1 │
        # ├───────┘               │           └────────────────┘
        # │ 1 1 1   1 0 ... 0     │
        # │ ...                   │
        # └───────────────────────┘
        wei = F.softmax(wei, dim=-1) # At this moment wei is a matrix with the percentages that express how much attention pay to each token
        wei = self.dropout(wei) # This dropout brings several benefits to training - way more than it seems

        
        v = self.value(tokens_embedding)
        out = wei @ v # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out # It's the context-aware representation of each token


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads running in parallel and finally merged representations"""

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        # Each head independently specializes in different patterns because their initial weights are randomnly initialized, also dropout helps
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # This nn.Linear is necessary because simple concatenation would put the same token representation in 6 different channels, so they have to be merged
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens_embedding):
        # Concatenate tensors of shape (B, T, head_size) --> (B, T, n_embd)
        out = torch.cat([h(tokens_embedding) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """Position-wise MLP: gives each token individual compute capacity after gathering context via attention."""

    def __init__(self, n_embd: int):
        super().__init__()
        # Standard Transformer ratio: expand inner layer by 4x (384 -> 1536), apply ReLU, then project back to 384
        # Why multipy by 4 the dimensions and not by another number?
        # Because 4x balances parameters between Attention (1/3) and FeedForward (2/3), giving tokens room to separate features without exploding compute.
        # When the context window grows to thousands of tokens, major optimizations like FlashAttention or GQA are needed
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # Expands each token to a higher dimensionality (1536-D) to unpack & combine the clues gathered across heads/past tokens
            nn.GELU(),                      # Complements linear attention by adding non-linear. ReLU was used here by Andrej, but I prefered to implement GELU since it is what GPT-2 originally uses and because it doesnt completely zeroes any neuron it performs slighly better
            nn.Linear(4 * n_embd, n_embd),  # Compresses the processed features back down to n_embd (384-D) to add back onto the residual highway
            nn.Dropout(dropout),
        )



    def forward(self, tokens_embedding):
        return self.net(tokens_embedding)


class Block(nn.Module):
    """One full Transformer Decoder block: Communication (Multi-Head Attention) + Computation (Feed-Forward)."""

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        # Split embedding channels evenly across heads (384 // 6 = 64 channels per head)
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
       
       # Normalize inputs before multi-head self-attention and before FeedForward ,i.e, giving each token's embedding values a mean of 0 and a std dev of 1. 
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)


    def forward(self, tokens_embedding): # Residual connections
        
        # Side arrow #1 (skips LayerNorm + MultiHeadAttention and merges)
        tokens_embedding = tokens_embedding + self.sa(self.ln1(tokens_embedding))
        #                  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ ▲
        #                  │                └── This `+` IS the ⊕ circle
        #                  └── This untouched copy IS the side arrow

        # Side arrow #2 (skips LayerNorm + FeedForward and merges)
        tokens_embedding = tokens_embedding + self.ffwd(self.ln2(tokens_embedding))
        #                  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ ▲
        #                  │                └── This `+` IS the second ⊕ circle
        #                  └── This untouched copy IS the second side arrow

        return tokens_embedding

    

class GPTLanguageModel(nn.Module):
    """Complete Decoder-Only Generative Pre-trained Transformer (GPT)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # Stack `n_layer` Transformer blocks sequentially
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)]) # Stack the training blokcs
        self.ln_f = nn.LayerNorm(n_embd)  # Final LayerNorm right before the output classifier
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights) # Initialize weights cleanly with mean 0 and std 0.2

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_batch, targets=None):
        B, T = input_batch.shape

        # Text and position embeddings
        tok_emb = self.token_embedding_table(input_batch)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
        # pos_emb table (T rows = seat positions, 384 cols = learnable features):
        #                  Col 0    Col 1   ...   Col 383
        # Row 0   (1st)  [ 0.014,  -0.021,  ...,  -0.011 ]
        # Row 1   (2nd)  [-0.008,   0.032,  ...,   0.027 ]
        # ...
        # Row T-1 (last) [ 0.009,  -0.028,  ...,  -0.006 ]
        tokens_embedding = tok_emb + pos_emb  # (B, T, n_embd)



        tokens_embedding = self.blocks(tokens_embedding)  # (B, T, n_embd) -> deep contextual representations
        
        # Create this ln_f after the chain o blocks and not as the final output of each block is the main difference between GPT1 and GPT2. 
        # In GPT 1 ln comes after the Multi-head attention and after the Feed forward, while in GPT2 they are before and that's why we need a final ln after the chain of blocks
        tokens_embedding = self.ln_f(tokens_embedding)    # (B, T, n_embd)

        # Just the final decode from the n_embed dimensional space to the vocab_size dimensional space
        logits = self.lm_head(tokens_embedding)          # (B, T, vocab_size)

        if targets is None:
            loss = None
        else: #Loss calculation between the logit and the real target, for it .view is used to do the reshapings
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, input_batch, max_new_tokens: int):
        for _ in range(max_new_tokens):
            # Crop running context to the last `block_size` tokens so positional embeddings never go out of bounds
            cropped_input = input_batch[:, -block_size:]
            logits, _ = self(cropped_input) # this line is equivalent to self.forward(cropped_input, targets=None), but is better to keep it inthis way to maintain all pytorch features
            logits = logits[:, -1, :]  # We only care about the last prediction with the full block_size context or less if there is less context generated yet.
            probs = F.softmax(logits, dim=-1)  # Here we get the full probabilities for the whole vocab_size
            next_token = torch.multinomial(probs, num_samples=1)  # Randomizes by weighted random sampling the next token to not make the LM repetitive over the same sentences patterns
            input_batch = torch.cat((input_batch, next_token), dim=1)  # (B, T+1)

        return input_batch


# =============================================================================
# 6. Training & Generation
# =============================================================================
# Only runs when you execute this file directly (prevents training from starting automatically if you import classes from this script later)
if __name__ == "__main__":
    # Instantiate the model and move all its weights to the active device (GPU/MPS/CPU) so everything lives on the same hardware
    model = GPTLanguageModel(vocab_size).to(device)

    # Count every single trainable weight and bias in the model and convert the total into millions (e.g., 12.34M)
    total_params = 0
    for p in model.parameters():
        total_params += p.numel()  # .numel() = "number of elements" inside this weight/bias tensor
    param_count_m = total_params / 1_000_000

    print(f"Model parameters: {param_count_m:.2f}M")

    should_train = TRAIN_MODEL
    if not should_train and not os.path.exists(CHECKPOINT_PATH):
        print(f"TRAIN_MODEL=False, but '{CHECKPOINT_PATH}' was not found -> training from scratch instead.")
        should_train = True

    if should_train:
        # Find the fastest micro-batch for your GPU, then accumulate gradients up to batch_size (or run 1 step if uncapped > batch_size)
        micro_batch_size = find_optimal_batch_size(model)
        grad_accum_steps = max(1, batch_size // micro_batch_size)
        effective_batch_size = micro_batch_size * grad_accum_steps
        print(f"Effective batch_size: {effective_batch_size} ({micro_batch_size} micro-batch x {grad_accum_steps} grad_accum_steps)\n")
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)  # Best overall optimizer that has become the standard

        # Start with infinity so the very first validation loss is guaranteed to be lower and saved as our initial best
        best_val_loss = float("inf")
        no_improve_count = 0  # Tracks how many eval checks in a row failed to improve (for early stopping)

        for step in range(max_iters):

            # Pause every `eval_interval` steps (and on the very last step) to check real train/val progress
            if step % eval_interval == 0 or step == max_iters - 1:
                losses = estimate_loss()
                # Don't be fooled if BPE's raw val loss (~4.0) looks way worse than Karpathy's char-level (~1.48)!
                # Raw loss is per token: predicting a ~2.86-char chunk out of 2,000 choices naturally has a higher loss
                # than predicting 1 char out of 65. Dividing by chars_per_token (`nats/char`) puts both on the same scale
                # (BPE actually beats Karpathy at ~1.41 vs ~1.48 nats/char, and peaks earlier because BPE compresses the book ~2.86x).
                val_nats_per_char = losses["val"] / chars_per_token

                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    no_improve_count = 0
                    # state_dict() saves only the learned weights (not the whole Python class), which is the standard PyTorch way
                    torch.save(model.state_dict(), CHECKPOINT_PATH)
                    status = "[new best saved]"
                else:
                    no_improve_count += 1
                    status = f"no improvement ({no_improve_count}/{patience})"

                print(
                    f"step {step} | train loss: {losses['train']:.4f} | "
                    f"val loss: {losses['val']:.4f} ({val_nats_per_char:.4f} nats/char) | {status}"
                )

                # Early stopping: stop training if val loss stopped improving, so we don't waste time or overfit
                if no_improve_count >= patience:
                    print(f"\nEarly stopping triggered at step {step}. Best val loss: {best_val_loss:.4f}")
                    break

            # Core PyTorch training step with Gradient Accumulation (Zero Grads -> Forward/Backward x N -> Update)
            # Clear old gradients from the previous step (set_to_none=True is slightly faster and uses less memory than filling them with zeros)
            optimizer.zero_grad(set_to_none=True)
            for _ in range(grad_accum_steps):
                input_batch, target_batch = get_batch("train")
                # Only wrap the forward pass in amp_ctx(); loss.backward() should run outside it
                with amp_ctx():
                    logits, loss = model(input_batch, target_batch)  # Forward pass: get predictions and see how wrong they are
                # Divide loss by grad_accum_steps because PyTorch sums gradients across backward() calls,
                # so this keeps the final gradient identical to running one full batch_size=64 step
                (loss / grad_accum_steps).backward()
            optimizer.step()  # Update all weights once we've accumulated the full effective batch_size

        # Reload the best checkpoint saved during training (the final step isn't always the best if it started overfitting)
        print(f"\nLoading best model from '{CHECKPOINT_PATH}' (val loss: {best_val_loss:.4f})...")
    else:
        print(f"TRAIN_MODEL=False -> Skipping training and loading '{CHECKPOINT_PATH}'...")

    # map_location puts the weights straight onto our active device; weights_only=True is a PyTorch security best practice
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()  # Switch off dropout since we are done training and now generating text

    print("\n--- Generated Shakespeare Sample ---")
    prompt = "To be, or not to be,"
    start_context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)


    with torch.no_grad():  # Tell PyTorch not to track gradients during generation (saves memory and runs faster)
        # generate() returns a 2D tensor of shape (1, 501); [0] grabs that single sequence, and .tolist() turns it into a plain Python list for decode()
        generated_ids = model.generate(input_batch=start_context, max_new_tokens=200)[0].tolist()
    print(decode(generated_ids))
