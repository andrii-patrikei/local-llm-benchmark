# Setup

[Back to README](../README.md)

## Hardware

| Component | Details |
|---|---|
| CPU | AMD Ryzen 9 9950X, 16 cores / 32 threads, AVX-512 (incl. BF16/VNNI) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, 16 GB GDDR6X |
| Display | Monitor on the CPU's integrated GPU, so all 16 GB VRAM go to the model |
| RAM | 32 GB DDR5 (about 28 GiB usable), 8 GB swap |
| Disk | 1 TB NVMe |

## Software

| Layer | Version / notes |
|---|---|
| OS | Ubuntu 26.04 |
| Driver | NVIDIA 620.73.04, CUDA 13.5 |
| Studio environment (v0.1.934) | Python 3.13.17, PyTorch 2.11.0+cu130, Transformers 5.5.4, CUDA backend (runtime 13.0). Other engines offered (vLLM, SGLang, Strata, ExLlamaV3) not installed; all runs use llama.cpp |
| Inference app | Unsloth Studio 2026.12.5, app version **v0.1.933-beta** for all runs up to and including the repeatability tests; later runs on **v0.1.934-beta** (package 2026.12.8), marked as such (web UI with a code sandbox and MCP client) |
| Inference engine | llama.cpp `llama-server`, build 13146 (bundled by Unsloth), CUDA archs 75/80/86/89. After the update: `b13146-mix-b2e591c`, the same base build, so speed changes come from Unsloth's settings (automatic MTP / DFlash2 choice), not a new engine |
| Sandbox languages | Python 3.13.17 (NumPy 2.5.4, matplotlib 3.10.9, Plotly 7.2.0), g++ 15.2 (C++17, OpenMP), R 4.6.2 (Rcpp, Rmpfr, png), Julia 1.13.5 |
| Precision libraries | MPFR 4.2.2 + GMP, mpreal.h, Rmpfr |

### Sandbox notes

- R's `etc` files in `/usr/lib/R/etc` were symlinks the sandbox could not follow; they were replaced with copies (backup kept) so `Rscript` and Rcpp work inside the sandbox.
- Julia was installed with juliaup and copied to a system path visible to the sandbox.
- The sandbox Python is Unsloth's own environment. Packages installed into a per-chat sandbox folder disappear in new chats, so permanent packages are installed into the main Unsloth environment:
  ```bash
  uv pip install --python ~/.unsloth/studio/unsloth_studio/bin/python plotly gmpy2 mpmath
  ```
- The model is not allowed to install packages or use sudo (custom instructions); missing tools are reported instead.
- Each chat gets its own new sandbox folder (`~/.unsloth/studio/sandbox/__LOCALID_*`), and the model cannot see the user's home folder. Input files are copied in from a terminal after the chat starts (send `pwd` first) and before the prompt. Helpers used for this:
  ```bash
  lastbox() { ls -td ~/.unsloth/studio/sandbox/__LOCALID_* | head -1; }
  tosandbox() { cp -r ~/llm-tests/"$1"/_inputs/. "$(lastbox)"/ && ls "$(lastbox)"; }
  saverun() {   # saverun prec-py ista u934 r4 -> ~/llm-tests/prec-py/<date>_ista_u934_r4/
    local dst=~/llm-tests/$1/$(date +%F)_$2_$3_$4
    mkdir -p "$dst" && cp -r "$(lastbox)"/. "$dst"/ && echo "saved to $dst"
  }
  ```
- Server flags set by Unsloth v0.1.934 (seen with `ps`): `--jinja`, speculative decoding `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic`, and `--chat-template-kwargs {"preserve_thinking": true}`. No sampling flags at startup: temperature, top-p and penalties are sent by the app with each request. `preserve_thinking` keeps earlier thinking in the context, which matters after a "continue" nudge.

## Models

Both files are **Qwen4-35B-A3B** (35B total parameters, ~3B active per token, 256 experts, hybrid attention).

| | Unsloth UD-Q4_K_XL | ISTA-DASLab GSQ-RCO IQ3_XXS |
|---|---|---|
| Main weights (split 1 of 2) | 24 GB | 15.5 GB |
| Quantization | Unsloth dynamic 4-bit | Non-uniform 3.25 bpw (GSQ + RCO) |
| Generation speed here | ~110 to 200 tok/s (depends on n-gram table and swap) | ~165 to 176 tok/s |

### The n-gram (engram) table

The model has a large per-layer token embedding table stored as **split 2 of 2**:

```
tensor: per_layer_token_embd.weight
shape:  128 x 160,003,584   (20.48 billion values)
IQ4_NL: 11.5 GB   (default, shared by both repos: verified same inode)
BF16:   41 GB     (optional download; does not fit in RAM next to the model)
```

Checked with llama.cpp's `gguf-py/gguf/scripts/gguf_dump.py` (split metadata: `split.no = 1`, `split.count = 2`, `split.tensors.count = 912`).

Swapping the table for the ISTA model: Unsloth Studio passed the BF16 table as the main model (`-m`), which llama.cpp rejects ("model must be loaded with the first split"). Since llama.cpp finds split 2 by file name, the fix was to point the `...-00002-of-00002.gguf` name at the BF16 file with a symlink, and back again afterwards.

## Server settings (best setup)

| Setting | Value | Why |
|---|---|---|
| Model | ISTA IQ3_XXS + IQ4_NL table | Same quality, faster, no swap |
| Context | 169,600 tokens | Compression at 81K caused spec errors |
| KV cache | q8_0 (K and V) | Halves KV memory with negligible quality loss |
| Flash attention | on | |
| Parallel slots | 1 recommended (`--kv-unified` shares the context) | |
| Fit | `--fit on`, `--fit-target 992` (keeps ~1 GB VRAM free) | Avoids CUDA OOM at long context |
| Speculative decoding | MTP draft (built into the model) | |
| Vision | on (the model views its own plots) | |
| MCP | kiwix (openzim-mcp), see [MCP.md](MCP.md) | |

Example server command line, as launched by Unsloth (paths shortened):

```
llama-server -m .../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  -c 169600 --flash-attn on --kv-unified --fit on --fit-target 992
  --cache-type-k q8_0 --cache-type-v q8_0 --ubatch-size 1024
  --spec-type draft-mtp --reasoning on --jinja
  --mmproj .../mmproj-Qwen4-35B-A3B-BF16.gguf --no-mmproj-offload
  --moe-cache-mib auto --metrics
```

## Memory

| Setup | RAM used | Swap | VRAM | Speed |
|---|---|---|---|---|
| ISTA + IQ4_NL | 23.7 to 24.5 GB | 0 B | ~15.3 / 16.0 GB | ~170 tok/s |
| ISTA + BF16 | 24 to 25 GB | 0.4 to 3.3 GB | ~15.3 / 16.0 GB | ~170 tok/s |
| Q4_K_XL + BF16 | 29.1 to 29.6 GB | 5.5 to 7.6 GB | ~15.3 / 16.0 GB | 83 to 111 tok/s |
| Q4_K_XL (early run) | llama-server killed by the OOM killer at 22.6 GB RSS during a Python Mandelbrot | | | |

Lessons:

- The **monitor on the iGPU** frees the whole dGPU for the model.
- Check for a **second loaded model** (`pgrep -a llama-server`) before blaming a model for memory use.
- Clear swap between measurements (`sudo swapoff -a && sudo swapon -a`) so runs are comparable.
- "available" in `free -h` matters; "buff/cache" is mostly the model files and is reclaimable.
