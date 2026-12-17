@echo off
REM Machine: LAPTOP (Windows, RTX 3070). Copy to D:\LLMs\servers\ and double-click.
REM Starts the Gemma researcher server on the laptop.
REM Double-click this file. Keep the window open while the agents run.
REM The key is read from D:\LLMs\servers\llm_key.txt (one line, same key as on the PC).

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set "GEMMA=D:\SOM\Unsloth\models\hub\models--unsloth--gemma-4-E4B-it-GGUF\snapshots\bfc15c382204943c3a8fff0c750b94ae2364d7a3\gemma-4-E4B-it-UD-Q4_K_XL.gguf"

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%GEMMA%" ^
  --host 0.0.0.0 --port 8080 --alias gemma ^
  --api-key %KEY% ^
  --parallel 5 --kv-unified -c 40960 ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --fit on --fit-ctx 40960 ^
  --jinja ^
  --temp 1.0 --top-p 0.95 --top-k 64 ^
  --metrics

pause
