# Library search

[Back to the agents](../README.md)

## Meaning-based search over small collections

This folder adds search by **meaning** over the Kiwix ZIM archives (Stack Exchange, DevDocs).
Kiwix's own search matches keywords; this one finds "sensitive dependence on initial
conditions" when you ask about "chaos".

| Part | What it does |
|---|---|
| EmbeddingGemma 2 | Turns text into 768 numbers that capture its meaning. Laptop, `servers/laptop/start_embed.bat`, port 8083 |
| `rag/zim_text.py` | Reads HTML articles out of ZIM files with `libzim` (no Kiwix app), strips menus and scripts |
| `rag/build_index.py` | Picks articles by keyword, splits them into ~220-word chunks, embeds them, saves the index |
| `rag/search.py` | Command-line search, to check an index finds sensible things |
| `--rag` in the step 2 script | Researcher and coder each get the top passages in their prompt; `record.json` logs which ones |

```bash
pip install libzim
python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
    --keywords-file rag/keywords_som.txt --scan-only           # count matches first
python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
    --keywords-file rag/keywords_som.txt --max-articles 3000 --out ../../indexes/som_stats
python -m rag.search ../../indexes/som_stats "why does quantization error go up"
python step2_one_hypothesis.py --rag ../../indexes/som_stats
```

The index (`vectors.npy` + `chunks.jsonl` + `meta.json`) is self-contained: after building,
the ZIM files are not needed for searching. A whole Stack Exchange site is millions of posts,
so indexes start from a keyword-filtered subset.

## Search in the big archives and papers

`zim_search.py` searches whole ZIM files (Wikipedia, Stack Overflow, DevDocs) and folders of
papers without embedding them first: each archive's own word index finds articles, BM25 picks
the best parts, and a reranker (Qwen3-Reranker-0.6B, laptop, port 8085) puts them in order.
`openalex.py` fetches metadata, abstracts and open full texts of papers into libraries
(`library_sets.json`). The papers themselves are never committed.

## What it is good for, measured

- **Not for predicting results.** With passages the models guessed outcomes no better (Qwen 8
  of 13 with, 9 without; the 4B model 16 of 39 with, 19 without).
- **Not for better ideas.** With papers 15 of 19 ideas were worth testing, without 13 of 15,
  and 89% of the ideas were the same.
- **For one question: is this already known?** That is step 8, the literature scout. Its
  "not found" only means not in this library: a plain web search found a key paper it missed.
