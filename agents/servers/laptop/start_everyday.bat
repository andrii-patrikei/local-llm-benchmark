@echo off
REM Machine: LAPTOP (Windows, RTX 3070, 8 GB). everyday.bat starts this file by itself, a double-click works too.
REM Starts the EVERYDAY model: Qwen3.5-9B Q4_K_M (5.7 GB) on port 8080, the same port as start_gemma.bat and start_swarm.bat, so run only one of them.
REM It is downloaded the first time (5.7 GB, and 0.9 GB for the eyes). The eyes stay in the normal memory, the card has no room for them.
REM The key is read from D:\LLMs\servers\llm_key.txt (one line, same key as on the PC).
REM Too slow, or no memory left on the card? Set CTX to 16384.

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set "LLAMA=D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe"
set "DIR=D:\LLMs\models\small"
set "FROM=https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main"
set "MODEL=%DIR%\Qwen3.5-9B-Q4_K_M.gguf"
set "EYES=%DIR%\eyes_Qwen3.5-9B.gguf"
set "CTX=32768"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"

if not exist "%DIR%" mkdir "%DIR%"
if not exist "%MODEL%" (
  echo Downloading the model, 5.7 GB. If it breaks off, start this file again, it goes on where it stopped.
  curl.exe -L --fail -C - -o "%MODEL%.part" "%FROM%/Qwen3.5-9B-Q4_K_M.gguf" && move "%MODEL%.part" "%MODEL%"
)
if not exist "%EYES%" (
  echo Downloading the eyes, 0.9 GB.
  curl.exe -L --fail -C - -o "%EYES%.part" "%FROM%/mmproj-BF16.gguf" && move "%EYES%.part" "%EYES%"
)
if not exist "%MODEL%" echo The download did not finish. Start this file again.
if not exist "%MODEL%" pause
if not exist "%MODEL%" exit /b 1
set "SEE="
if exist "%EYES%" set SEE=--mmproj "%EYES%" --no-mmproj-offload

"%LLAMA%" ^
  -m "%MODEL%" %SEE% ^
  --host 0.0.0.0 --port 8080 --alias everyday ^
  --api-key %KEY% ^
  --parallel 1 -c %CTX% ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --fit on --fit-ctx %CTX% ^
  --jinja --reasoning-budget 4096 ^
  --metrics

pause
