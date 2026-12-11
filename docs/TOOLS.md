# Tools used: by Qwen, by the Claude models, and during review

[Back to README](../README.md)

## 1. Qwen4-35B-A3B (local, Unsloth Studio)

### What I installed or added for the model

| Tool | What it is | How it was added |
|---|---|---|
| Unsloth Studio sandbox | Runs code the model writes: Python 3.13, g++ (C++17, OpenMP), R 4.6.2 (Rcpp, Rmpfr), Julia 1.13.5 | Built in; the model calls it as a tool |
| `view_image` | Lets the model look at its own PNG plots | Built in |
| **MCP: `openzim-mcp`** | One tool, `zim_query`, that searches offline documentation | `uv tool install openzim-mcp`, connected over HTTP (see [MCP.md](MCP.md)) |
| Kiwix archives (ZIM) | Offline DevDocs (R, C++, Python, Julia, scikit-learn), **Stack Overflow** (~107 GB), Cross Validated, Wikipedia | Downloaded with `aria2c` |
| Plotly 7.2 | Interactive HTML plots | `uv pip install` into the sandbox Python |
| MPFR manual | Offline MPFR documentation | `libmpfr-doc` package |
| gmpy2, mpmath, Rmpfr | Arbitrary-precision libraries | Already present in the sandbox |

### What actually helped

| Source | Used in | Did it help? |
|---|---|---|
| **Stack Overflow archive** | Python SOM (`imshow` extent/origin), Plotly SOM (dropdown `visible` pattern) | **Yes.** Fixed plot orientation across panels and gave a working dropdown. The clearest win from MCP |
| DevDocs C++ | C++ SOM (random engines, `std::min_element`) | Yes, correct RNG use; cited real pages |
| DevDocs R | R SOM, C++ SOM (`image`, `scale`) | Yes, correct heatmap orientation guards |
| DevDocs Julia | Julia SOM (`std`, `randperm`, `readdlm`) | Yes, confirmed sample vs population sd |
| DevDocs Python | Python runs | Little: the archive is standard library only, no NumPy/matplotlib. The model said so instead of inventing citations |
| Installed MPFR manual | C++ precision | Yes, found two of its own bugs (`mpfr_printf` vs `mpfr_fprintf`, `mpfr_init2`) |
| **Built-in help** (`?mpfr`, `?formatMpfr` in R; `help(gmpy2.mpfr)` in Python) | R and Python precision | **Yes.** Enough on its own; no MCP lookups were needed |
| Plotly (installed) | Plotly SOM, all precision runs | Yes; but hover bugs appeared twice (Plotly SOM, R precision), Python precision got it right |

**Verdict:** MCP did not raise scores by itself (runs with and without it scored about the same), but it fixed specific traps that would otherwise cost a debug loop, mainly **plot orientation** (from Stack Overflow) and API details. For numerical libraries, the language's built-in help was just as good. Biggest gap: no offline NumPy/matplotlib docs.

## 2. Claude models (precision task, run as helper agents)

Each run had the same prompt and instructions as Qwen, in a separate folder, with no access to the other runs or to this repo.

| Tool | Available | Notes |
|---|---|---|
| Shell (Bash) | Yes | Compile, run, check |
| File read/write | Yes | Read is also how they viewed their PNG |
| Web search / fetch | Yes | Replaces Qwen's offline docs |
| MCP `zim_query` | No | Told to use installed docs or official websites instead |
| Libraries | g++ 13.3, MPFR 4.2.1 headers, Python with matplotlib 3.11 and Plotly 7.2 | I installed `libmpfr-dev` and Plotly before the runs |

What each one reported using for documentation:

| Run | Tool calls | Docs it says it used |
|---|---|---|
| Opus 5.5, low effort | 7 | `/usr/include/mpfr.h`; MPFR manual from memory (said so) |
| Opus 5.5, high effort | 20 | MPFR manual sections (rounding, formatted output); header |
| Opus 5.5, max effort | 53 | Official MPFR web manual (no local copy), MPFR 4.0.0 change notes, GMP manual; header for prototypes |
| Sonnet 5.5 | 10 | Header declarations only; `mpfr_get_str` format from memory (said so) |
| Haiku 5.5 | 14 | Header (cited line numbers); small C test programs to check print formats |

Only Opus max says it opened the web manual; the others relied on the header and memory, and said so. More effort meant more lookups and more checks (7 tool calls at low, 53 at max).

**SOM task:** Sonnet looked nothing up; Opus low and Haiku cited one numpy.org page each; Opus high cited numpy (`argmin` tie rule, `Generator.choice`) and matplotlib's `imshow` origin page; Opus max used built-in `pydoc` help for every function it relied on and saved the pages in its folder.

## 3. During review (Claude Opus 5.5 as reviewer)

| Tool | Used for |
|---|---|
| Shell + Python/R/g++ | Re-running checks, comparing every error value across runs, recomputing |
| **gmpy2** (installed for review) | Independent third MPFR binding: found the C++ `1 − x` precision bug |
| Image viewing | Checking every plot |
| Web search / fetch | Finding the fix for the missing MCP button (Unsloth docs: stdio disabled with Remote/LAN on) |
| Helper agents | Running the Claude model comparison |
| File transfer from your computer | Copying run outputs when needed |

Review scripts written by me are labelled as such in `code/` (`crosscheck_gmpy2.py`, `write_iter_png.R`).
