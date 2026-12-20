@echo off
REM Machine: LAPTOP (Windows, RTX 3070). Copy to D:\LLMs\servers\ and double-click.
REM Starts the researcher SWARM: Nemotron 3.5 Bolt E4B (Gemma 4 E4B post-trained by NVIDIA)
REM on port 8080, the same port and settings as start_gemma.bat, so the two are a fair swap.
REM Run only one of start_gemma.bat / start_swarm.bat at a time.
REM In agents\config.json set "researcher" -> "model": "bolt-e4b".
REM The key is read from D:\LLMs\servers\llm_key.txt (one line, same key as on the PC).
REM
REM SLOTS / CTX: start with 5 slots x 8K (same as Gemma). For the 5 vs 8 vs 10 slot test,
REM keep CTX = SLOTS x 4096 or more and watch nvidia-smi.

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set "SLOTS=5"
set "CTX=40960"

REM Find the Unsloth download (the snapshot folder name is a hash, so search for the file).
set "SWARM="
for /r "D:\SOM\Unsloth\models\hub\models--unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF" %%F in (*UD-Q4_K_XL*.gguf) do set "SWARM=%%F"
if not defined SWARM (
  echo Bolt E4B UD-Q4_K_XL .gguf not found under D:\SOM\Unsloth\models\hub\
  echo Set SWARM in this file to the full path of the .gguf and run again.
  pause
  exit /b 1
)
echo Model: %SWARM%

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%SWARM%" ^
  --host 0.0.0.0 --port 8080 --alias bolt-e4b ^
  --api-key %KEY% ^
  --parallel %SLOTS% --kv-unified -c %CTX% ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --fit on --fit-ctx %CTX% ^
  --jinja ^
  --temp 1.0 --top-p 0.95 --top-k 64 ^
  --metrics

pause
