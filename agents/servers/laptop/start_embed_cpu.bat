@echo off
REM Machine: LAPTOP (Windows, RTX 3070). Copy to D:\LLMs\servers\ and double-click.
REM Starts the EmbeddingGemma 2 server on the laptop (port 8083) on the CPU ONLY, so the GPU
REM stays free for NemoChonk. Slower than start_embed.bat, but fine for comparing ideas
REM (a few hundred short texts). Do not run both versions at once (same port).
REM Double-click this file. Keep the window open while building or searching an index.
REM The key is read from D:\LLMs\servers\llm_key.txt (same key as everywhere else).
REM EMBED is the BF16 GGUF downloaded with Unsloth Studio.

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set "EMBED=D:\SOM\Unsloth\models\hub\models--unsloth--embeddinggemma-2-GGUF\snapshots\031f0d4b35536f69ab3509d4893c923264fcf253\embeddinggemma-2-BF16.gguf"

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%EMBED%" ^
  --host 0.0.0.0 --port 8083 --alias embed ^
  --api-key %KEY% ^
  --embeddings ^
  --parallel 4 -c 8192 -b 2048 -ub 2048 ^
  -ngl 0 --device none ^
  --metrics

pause
