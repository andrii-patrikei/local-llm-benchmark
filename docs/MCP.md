# MCP: offline documentation for the model

[Back to README](../README.md)

The model gets a documentation lookup tool through the **Model Context Protocol (MCP)**. All documentation is offline, stored as **Kiwix ZIM archives**, so lookups need no internet and cannot be affected by web content.

## Components

| Piece | Role |
|---|---|
| [Kiwix](https://kiwix.org) ZIM archives | Compressed offline copies of documentation and Q&A sites |
| [`openzim-mcp`](https://pypi.org/project/openzim-mcp/) | MCP server that searches and reads ZIM files; exposes one tool, `zim_query` |
| Unsloth Studio | MCP client; the model calls `zim_query` like any other tool |

## Archives used (technical subset)

| Archive | Content |
|---|---|
| DevDocs R | Base R and recommended packages (e.g. `image`, `scale` help pages) |
| DevDocs C++ | cppreference (e.g. `std::mersenne_twister_engine`, `std::min_element`) |
| DevDocs Python | Python standard library only (no NumPy / matplotlib pages) |
| DevDocs Julia | Julia base and standard library |
| DevDocs scikit-learn | scikit-learn API |
| Stack Overflow (2026-07, ~107 GB) | Full Q&A dump |
| Cross Validated | Statistics Q&A |
| Wikipedia (English) | General reference |

## Installation

```bash
# MCP server (isolated tool environment)
uv tool install --python 3.13 openzim-mcp      # -> ~/.local/bin/openzim-mcp

# Large ZIM downloads resume reliably with aria2c and the .meta4 file
aria2c --continue=true --check-integrity=true --auto-file-renaming=false \
       --file-allocation=none -x4 -s4 "<kiwix download URL>.zim.meta4"
```

## Connecting it to Unsloth Studio

**Option 1: stdio (local command).** Unsloth starts the server itself.

| Field | Value |
|---|---|
| Executable | `~/.local/bin/openzim-mcp` |
| Arguments | the ZIM folders, e.g. `~/Kiwix` and `~/.local/share/kiwix-desktop` |

**Option 2: HTTP (recommended).** Run the server once and connect by URL:

```bash
~/.local/bin/openzim-mcp --transport http --port 8001 ~/Kiwix ~/.local/share/kiwix-desktop
```

Server URL in Unsloth: `http://127.0.0.1:8001/mcp` (bound to localhost only).

### Why HTTP

The MCP button sometimes disappeared from the chat toolbar. Unsloth's documentation states that local (stdio) commands are disabled when Remote/LAN access is on, and recent releases restrict stdio servers further. Running the server over HTTP on 127.0.0.1 avoids both issues. Checklist when tools are missing: the per-server toggle **and** the "Use MCP Servers" master toggle on, then Refresh, then start a new chat.

## How the model used it (examples from the tests)

| Run | Lookup | Effect |
|---|---|---|
| Python SOM (ISTA) | Stack Overflow: `imshow` extent / origin | All three plot panels got the same orientation |
| Plotly SOM | Stack Overflow: subplot + dropdown `visible` pattern | Working dropdown for 4 component planes |
| C++ SOM (ISTA) | DevDocs C++ random engines; DevDocs R `image` | Correct RNG use; correct R heatmap orientation |
| Julia SOM | DevDocs Julia: `std`, `randperm`, `readdlm`, `argmin` | Confirmed sample vs population sd |
| R SOM | DevDocs R: `image`, `scale` | Orientation guards in the plotting code |
| C++ MPFR | Installed MPFR manual (`/usr/share/doc/libmpfr-doc`) | Found two bugs (`mpfr_printf` vs `mpfr_fprintf`, `mpfr_init2` storage) |
| R MPFR | Built-in R help: `?mpfr`, `?formatMpfr` (no MCP needed) | Confirmed string parsing and default round-to-nearest |
| Python MPFR | Built-in `help(gmpy2.mpfr)` (no MCP needed) | Correct context precision and 60-digit formatting |

When a lookup found nothing (for example NumPy in the stdlib-only Python archive), the model said so instead of inventing a citation. In runs where MCP was not connected, it cited official URLs from memory and marked them as such.

See [TOOLS.md](TOOLS.md) for a summary of every tool and whether it helped.

## Gaps and next additions

- DevDocs **NumPy** and **matplotlib**: added after the benchmark runs (built with Kiwix `devdocs2zim`); first used in the v5 retest.
- DevDocs **pandas** and **SciPy**: still missing.
- Computational Science Stack Exchange (numerical methods, HPC).
- Built-in help as a second source: `help()` in Python, `?topic` in R, `@doc` in Julia, `-doc` packages for C/C++ libraries.
