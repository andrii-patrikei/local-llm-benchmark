@echo off
REM Machine: LAPTOP (Windows). Save anywhere, for example D:\LLMs\servers\, and double-click.
REM Starts Nano (NemoChonk 95B, ISTA IQ2_S, 34 GB) as the REVIEWER: one chat with 360,448 tokens, thinking on max. Port 8086. Close all other model windows first.

set "QUANT=GSQ-RCO-IQ2_S"
set "SLOTS=1"
set "CTX=360448"
set "FIT=--fit on --fit-target 1024"
REM THINK: so many tokens of thinking for one answer, then the server ends it and the model has to act.
set "THINK=24576"

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set /a THREADS=%NUMBER_OF_PROCESSORS%/2

set "MODEL="
call :find "D:\SOM\Unsloth\models\hub\models--ISTA-DASLab--NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
if not defined MODEL call :find "D:\SOM\Unsloth\models"
REM set "MODEL=D:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"
if not defined MODEL (
  echo No %QUANT% .gguf found for NemoChonk. Set MODEL in this file to the full path
  echo of the file and run again.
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
  --reasoning-effort max ^
  --reasoning-budget %THINK% ^
  --reasoning-budget-message "Thinking time is over. Now act and use a tool." ^
  --metrics

pause
exit /b

REM Search one folder for the first part of the %QUANT% file (skips mmproj and parts 2+).
:find
if not exist "%~1" exit /b
pushd "%~1"
for /r %%F in (NemoChonk*%QUANT%*.gguf) do (
  echo %%~nxF| findstr /i "mmproj" >nul || (
    echo %%~nxF| findstr /i /r "0000[2-9]-of- 000[1-9][0-9]-of-" >nul || set "MODEL=%%F"
  )
)
popd
exit /b
