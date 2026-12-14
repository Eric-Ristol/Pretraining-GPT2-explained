# GPT-2 From Scratch —  Watch-Along Edition

A beginner-friendly, cross-platform companion to Andrej Karpathy's [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) — designed to guide you **minute by minute** alongside the video and teach you some extra stuff.

## Who is this for?
 Anyone comfortable with Python and basic Object-Oriented Programming (e.g., 2nd–3rd year CS students or developers exploring ML). No deep PyTorch mastery required — tensor shapes, PyTorch quirks, and architecture decisions are explained right where they happen.

---

## Why This Repo Exists

Karpathy's lecture is one of the best deep-learning walkthroughs on the internet, especially for self-attention intuition. Still, following along can be rough:

- It moves fast and assumes comfort with PyTorch idioms (`view`, `register_buffer`, `masked_fill`, broadcasting, `nn.Module` hooks).
- It runs in Linux/Colab so doesn't directly runs in your computer
- Uses short variable names (`xb`, `yb`, `ix`, `m`) and some weird pytorch functions that are unexplained
- Decides to stick to haracter-level tokens, but in real life, tokenization is what is used.
- At the end of the lecture he focuses heavily on self-attention theory and moves quickly through assembling the full GPT-2 architecture so you end up perfectly understanding self-attention but barely understanding the whole architecture.

This repo mirrors the video's progression so you can study side-by-side, while **spelling out every line** of the video while upgrading the code and explaing in deep every tricky line and finally a GPT-2 that keeps this deep explanations with a diagram that facilitates the undersanding of the code you are reading.

---

## Watch-Along Roadmap (Follow the Video Step by Step)

Use this map while watching [Karpathy's video](https://www.youtube.com/watch?v=kCc8FmEb1nY) so you always know **which file to open and when to switch**:

```text
00:00 – 42:13    BigramLM/bigram_noattention_allcompu.ipynb or the exact copy of Karpathy's code but just 
                 with improved explataionts in BigramLM/bigram_noattention_original.ipynb
      │
      ▼
42:13 – 58:26    Attention_mechanisms.ipynb
      │
      ▼
58:26 – 1:19:15  Attention_mechanisms.ipynb (Q/K/V & notes)  ──▶ Applying it to the BigramLM ──▶  BigramLM/bigram_selfattention.py (Single-Head LM)
      │
      ▼
1:19:15 – End+   gpt_2.py  +  GPT-2_Architecture.jpeg         (Full Multi-Head GPT-2 & beyond the video)
```

| Video Timestamp | What Karpathy Covers | Go Here in This Repo | Notes & What's Added Here |
| :--- | :--- | :--- | :--- |
| [00:00](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=0s) – 07:52 | Intro: ChatGPT, Transformers, Shakespeare | *Watch & check* [`GPT-2_Architecture.jpeg`](GPT-2_Architecture.jpeg) | Preview the final architecture you're building toward and compare with the original transformer arch to understand the differences. |
| [07:52](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=472s) – 09:28 | Reading Tiny Shakespeare | [`BigramLM/bigram_noattention_allcompu.ipynb`](BigramLM/bigram_noattention_allcompu.ipynb) *(Sections 1–2)* | Auto-detects your GPU and downloads `input.txt` via Python `urllib` (no Linux-only `!wget`). |
| [09:28](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=568s) – 14:27 | Tokenization & train/val split | [`BigramLM/bigram_noattention_allcompu.ipynb`](BigramLM/bigram_noattention_allcompu.ipynb) *(Sections 3–4)* | Flip `USE_BPE` (`True`/`False`) to feel the difference between 65 chars and a customizable Byte-Level BPE. |
| [14:27](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=867s) – 22:11 | Batches & `block_size` | [`BigramLM/bigram_noattention_allcompu.ipynb`](BigramLM/bigram_noattention_allcompu.ipynb) *(Section 4)* | Descriptive names (`starting_points`, `input_batch`, `target_batch`) + explicit shape explanations. |
| [22:11](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1331s) – 42:13 | BigramLM, loss, generation & `estimate_loss()` | [`BigramLM/bigram_noattention_allcompu.ipynb`](BigramLM/bigram_noattention_allcompu.ipynb) *(Sections 5–6)* | Includes `estimate_loss()` and normalized `nats/char` right inside the notebook. *(Leave this notebook at `42:13`.)* |
| [42:13](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2533s) – 58:26 | Self-Attention toy math (v1 loop → v2 matmul → v3 softmax) | **Switch to** [`Attention_mechanisms.ipynb`](Attention_mechanisms.ipynb) *(Cells 1–6)* | Hands-on tensor math showing how lower-triangular masking (`tril`) + softmax perform causal averaging. |
| [58:26](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3506s) – 1:19:15 | Positional encodings, Self-Attention v4 (Q/K/V), 6 notes & scaling (`1/√d_k`) | Finish [`Attention_mechanisms.ipynb`](Attention_mechanisms.ipynb), then **switch to** [`BigramLM/bigram_selfattention.py`](BigramLM/bigram_selfattention.py) | Plain-English Q/K/V analogy + a standalone trainable single-head `SelfAttentionLM`. |
| [1:19:15](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=4755s) – 1:47:11 | Multi-Head Attention, Feed-Forward, Residuals, Pre-LayerNorm, Dropout & Scaling | **Switch to** [`gpt_2.py`](gpt_2.py) *(Sections 5–6)* + [`GPT-2_Architecture.jpeg`](GPT-2_Architecture.jpeg) | Keep the diagram open next to `gpt_2.py` — every layer (`ln1`, `sa`, `ln2`, `ffwd`, `ln_f`, `lm_head`) and residual `⊕` matches the code 1-to-1. |
| [1:47:11](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=6431s) – **Beyond** | nanoGPT wrap-up + upgrades past the video | Stay in [`gpt_2.py`](gpt_2.py) *(Sections 1–6)* | Goes past the video with **GELU**, **real tokenization**, **auto hardware tuning**, **early stopping**, and **checkpoint saving**. |

---

## GPT-2 Architecture Map

Keep this diagram open while reading [`gpt_2.py`](gpt_2.py).

![GPT-2 Architecture](GPT-2_Architecture.jpeg)

---

## What's Improved Beyond the Original Video

| Feature | Karpathy's Video | This Repo |
| :--- | :--- | :--- |
| **Tokenization** | Character-level only (`65` chars) | Toggleable **Byte-Level BPE** (`USE_BPE`) or character-level so you can feel how tokenization changes model quality |
| **Hardware Support** | Google Colab / NVIDIA CUDA | Works out of the box on **NVIDIA, AMD, Apple Silicon (Mac), Intel GPUs, and CPU** |
| **Auto Batch Tuning** | Fixed `batch_size = 64` | Automatically finds the fastest batch size for your computer and accumulates batches up to `64`, so any machine trains with the same results as Karpathy's GPT (just taking longer on slower hardware) |
| **GPT-2 Fidelity** | `ReLU` activation | Closer to real GPT-2 (**`GELU`**, Pre-LayerNorm + final LayerNorm). This can make getting slighlty better results than the original repo GPT |
| **GPT-2 and GPT-1 main difference** | GPT-2 Layer Norm positions | I keep them but explain why the Final LayerNorm is necessary and why it is not in GPT-1. I will create a twin GPT-1 to compare the performance differences in another repo |
| **Training Extras** | Fixed steps, unprompted generation | Early stopping, automatic best-checkpoint saving, and prompted text generation |
| **Learning Experience** | Compact live-coded names | Clear variable names, tensor shapes on every step, inline ASCII sketches, and a matching architecture diagram |

---

## Results Comparison (Tiny Shakespeare)

Real runs comparing Karpathy's original `v2.py` against this repo across Apple Silicon (Mac MPS) and Google Colab (Tesla T4):

| Run | Tokenizer | Hardware & Auto Batch | Best Step | Raw Val Loss | Fair Comparison (`nats/char`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Karpathy (`v2.py`, ReLU)** | Char (`65`) | NVIDIA GPU (`64 × 1`) | `4500` | `1.4804` | `1.4804` |
| **This repo (`gpt_2.py`, GELU)** | Char (`65`) | Mac MPS (`64 × 1`) | `3500` | `1.4850` | `1.4850` |
| **This repo (`gpt_2.py`, GELU)** | Char (`65`) | Colab T4 (`8 × 8` accum) | `3500` | `1.4652` | `1.4652` |
| **This repo (`gpt_2.py`, GELU)** | BPE (`2000`) | Mac MPS (`64 × 1`) | `1000` | `4.0432` | **`1.4156`** |
| **This repo (`gpt_2.py`, GELU)** | BPE (`2000`) | Colab T4 (`8 × 8` accum) | `1000` | `4.0384` | **`1.4139`** |

> **Why does BPE's raw loss (`~4.04`) look worse than character-level (`~1.48`)?**
> Raw cross-entropy loss is measured **per token**, not per character. Predicting a ~2.86-character BPE chunk out of `2,000` choices naturally has a higher per-token loss than predicting `1` character out of `65`. Dividing by `chars_per_token` (`2.86`) puts both on the exact same per-character scale (`nats/char`), where BPE actually **beats** Karpathy (`1.41` vs `1.48`) — and peaks much earlier (step `1000` vs `4500`) because BPE compresses Tiny Shakespeare `2.86×` so each step covers more of the text. Notice also how Mac (`64 × 1`) and Colab T4 (`8 × 8` gradient accumulation) reach virtually identical validation loss!

---

## Quick Start

### 1. Clone & Set Up an Environment

```bash
git clone https://github.com/Eric-Ristol/Pretraining-GPT2-explained.git
cd Pretraining-GPT2-explained
python3 -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

- **macOS (Apple Silicon `mps` / CPU) & Linux:**
  ```bash
  pip install -r requirements.txt
  ```
- **Windows with an NVIDIA, AMD, or Intel Arc GPU:**
  > Plain `pip install torch` on Windows installs the **CPU-only** build. Install the GPU build for your card first from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), then install the remaining dependencies:
  ```bash
  pip install -r requirements.txt
  ```
  *(For older DirectX 12 Windows GPUs, `pip install torch-directml` is also supported as a fallback.)*



> **Running on CPU only?** The Bigram notebook, Attention sandbox, and `bigram_selfattention.py` run comfortably on CPU. Full `gpt_2.py` (~12.3M params with BPE) is **very slow on CPU** — if you don't have a GPU, reduce `n_embd = 128`, `n_head = 4`, `n_layer = 3`, `block_size = 64`, and `max_iters = 1000` at the top of `gpt_2.py` (or run on free Google Colab).

## Easy Experiments to Try

At the top of `BigramLM/bigram_noattention_allcompu.ipynb`, `BigramLM/bigram_selfattention.py`, and `gpt_2.py`:
- Flip **`USE_BPE = False`** vs **`USE_BPE = True`** and compare `nats/char` and generated text quality.
- Change **`VOCAB_SIZE`** (e.g., `500` vs `2000` vs `4000`) — `gpt_2.py` automatically detects the mismatch and retrains `tokenizer_gpt2.json`.
- Set **`TRAIN_MODEL = False`** in `gpt_2.py` after your first run to skip training and test different prompts straight from `best_gpt.pt` or just put it in a notebook and copy the last lines in another cell.
- Swap `input.txt` with your own text dataset to train a tiny GPT on anything you like.

---

## Repository Structure

```text
.
├── BigramLM/
│   ├── bigram_noattention_allcompu.ipynb  # Start here (00:00–42:13): cross-platform Bigram + BPE toggle
│   ├── bigram_noattention_original.ipynb  # Earlier raw draft kept for reference closer to the original
│   └── bigram_selfattention.py            # Single-head causal self-attention LM (1:02–1:19)
├── Attention_mechanisms.ipynb             # Interactive attention math & Q/K/V playground (42:13–1:19)
├── gpt_2.py                               # Full annotated GPT-2 script (1:19–End+)
├── GPT-2_Architecture.jpeg                # Visual architecture diagram mapped to gpt_2.py
├── input.txt                              # Tiny Shakespeare dataset (~1.1 MB)
└── requirements.txt                       # Python dependencies (torch, numpy, tokenizers, jupyter)
```

---

## Note on AI Usage

In the spirit of transparency: I used AI as a productivity accelerator while building this. Specifically it was used to help draft some of the repetitive explanations and inline comments, generate the `GPT-2_Architecture.jpeg` diagram, adapt the cross-platform hardware detection (since I developed and tested this on a Mac), and brainstorm the dynamic `batch_size` scaling benchmark.

That said, **every piece of code, diagram, and comment has been personally reviewed, understood, and curated by me** to make sure it actually helps learners follow along cleanly, though any suggestion/feedback is welcome.

---

## Credits

- **Andrej Karpathy** for the original [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture, [`nanoGPT`](https://github.com/karpathy/nanoGPT), and the Tiny Shakespeare dataset.
