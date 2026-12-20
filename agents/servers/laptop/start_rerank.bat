@echo off
REM Machine: LAPTOP (Windows, RTX 3070). Copy to D:\LLMs\servers\ and double-click.
REM Starts the RERANKER (Qwen3-Reranker-0.6B, Q8_0, ~0.64 GB) on port 8085, next to the
REM swarm (8080) and EmbeddingGemma (8083). The PC agent sends it up to ~100 passages
REM per search over Tailscale and keeps the best ones (rag/zim_search.py).
REM The key is read from D:\LLMs\servers\llm_key.txt (same key as everywhere else).
REM
REM Download once (official llama.cpp conversion; some other GGUFs of this model give
REM all scores near 0): https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF
REM e.g. in Unsloth Studio search "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF", or put the
REM .gguf in D:\LLMs\models\ . The script looks in both places.

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"

set "RERANK="
for /r "D:\SOM\Unsloth\models\hub\models--ggml-org--Qwen3-Reranker-0.6B-Q8_0-GGUF" %%F in (*.gguf) do set "RERANK=%%F"
if not defined RERANK if exist "D:\LLMs\models" for /r "D:\LLMs\models" %%F in (*eranker*.gguf) do set "RERANK=%%F"
REM set "RERANK=D:\path\to\qwen3-reranker-0.6b-q8_0.gguf"
if not defined RERANK (
  echo Reranker .gguf not found. Download ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF, or set RERANK in this file.
  pause
  exit /b 1
)
echo Model: %RERANK%

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%RERANK%" ^
  --host 0.0.0.0 --port 8085 --alias rerank ^
  --api-key %KEY% ^
  --reranking ^
  --parallel 2 -c 8192 -b 4096 -ub 4096 ^
  -ngl 99 ^
  --metrics

pause
