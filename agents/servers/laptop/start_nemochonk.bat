@echo off
REM Machine: LAPTOP (Windows). Copy to D:\LLMs\servers\ and double-click.
REM Starts NemoChonk 95B-A7B (Mistral 5 Nano Preview), the panel's "different thinker",
REM split between the GPU (attention, shared layers, some experts) and RAM (the other
REM experts). Port 8086, alias nemochonk. Keep the window open while it runs.
REM
REM Before starting: close the swarm (8080), the reranker (8085) and the Bolt 74B (8084),
REM so the GPU and RAM are free. Run start_embed_cpu.bat for the embedder instead.
REM The key is read from D:\LLMs\servers\llm_key.txt.
REM
REM Settings you may change:
REM   QUANT   which Unsloth file to use (UD-IQ3_XXS = 48 GB, UD-IQ2_XXS = 34 GB)
REM   SLOTS   parallel requests (1, 2 or 4; measure which is fastest in total)
REM   CTX     context for ALL slots together (16384 = 4096 per slot with 4 slots)
REM   FIT     "--fit on" lets llama-server put as much as fits on the GPU by itself.
REM           It only works WITHOUT -ngl (with -ngl it says "n_gpu_layers already set by
REM           user, abort"). Manual instead: set FIT=-ngl 99 --n-cpu-moe 60 and lower the
REM           number until VRAM is ~7 GB (fewer layers with experts on the CPU = more VRAM).
REM If loading fails with "unknown model architecture", this llama.cpp is older than the
REM model (Dec 17, 2026): update Unsloth Studio and write the new build next to results.

set "QUANT=UD-IQ3_XXS"
set "SLOTS=1"
set "CTX=16384"
set "FIT=--fit on --fit-target 1024"
REM THINK: thinking budget in tokens. At effort "low" this model still thinks 4,000+
REM tokens on a research question (tested Dec 20), so the server cuts it off at THINK,
REM adds the message below, and the model writes its answer. 0 = no thinking at all,
REM -1 = no limit.
set "THINK=1500"

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set /a THREADS=%NUMBER_OF_PROCESSORS%/2

set "MODEL="
call :find "D:\SOM\Unsloth\models\hub\models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF"
REM set "MODEL=D:\path\to\NemoChonk-...-00001-of-0000N.gguf"
if not defined MODEL (
  echo No %QUANT% .gguf found for NemoChonk. Set MODEL in this file to the full path
  echo of the first part ^(...-00001-of-...gguf^) and run again.
  pause
  exit /b 1
)
echo Model:   %MODEL%
echo Slots:   %SLOTS%   Context: %CTX%   Threads: %THREADS%   Placement: %FIT%   Think budget: %THINK%

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%MODEL%" ^
  --host 0.0.0.0 --port 8086 --alias nemochonk ^
  --api-key %KEY% ^
  %FIT% ^
  -t %THREADS% ^
  --parallel %SLOTS% --kv-unified -c %CTX% ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --jinja ^
  --reasoning-effort low ^
  --reasoning-budget %THINK% ^
  --reasoning-budget-message "Thinking time is over. Now write the final answer." ^
  --metrics

pause
exit /b

REM Search one folder for the first part of the %QUANT% file (skips mmproj and parts 2+).
:find
if not exist "%~1" exit /b
pushd "%~1"
for /r %%F in (*%QUANT%*.gguf) do (
  echo %%~nxF| findstr /i "mmproj" >nul || (
    echo %%~nxF| findstr /i /r "0000[2-9]-of- 000[1-9][0-9]-of-" >nul || set "MODEL=%%F"
  )
)
popd
exit /b
