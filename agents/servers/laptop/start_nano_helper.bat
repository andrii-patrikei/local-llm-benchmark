@echo off
REM Machine: LAPTOP (Windows). Save anywhere, for example D:\LLMs\servers\, and double-click.
REM Starts Nano (NemoChonk 95B) with or without its draft helper (MTP, 3.5 GB), to measure which way is the fastest. Port 8086.
REM Takes the ISTA file IQ2_S if it is there, otherwise the one of Unsloth. Close all other model windows first.

set "QUANT=GSQ-RCO-IQ2_S"
set "SLOTS=1"
set "CTX=114688"
set "FIT=--fit on --fit-target 1024"
REM THINK: so many tokens of thinking for one answer, then the server ends it and the model has to act.
set "THINK=8192"

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set /a THREADS=%NUMBER_OF_PROCESSORS%/2

set "MODEL="
set "HELPER="
call :find "D:\SOM\Unsloth\models\hub\models--ISTA-DASLab--NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
if not defined MODEL call :find "D:\SOM\Unsloth\models"
if not defined MODEL set "QUANT=UD-IQ3_XXS"
if not defined MODEL call :find "D:\SOM\Unsloth\models"
REM set "MODEL=D:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"
if not defined MODEL (
  echo No %QUANT% .gguf found for NemoChonk. Set MODEL in this file to the full path
  echo of the file and run again.
  pause
  exit /b 1
)
for /r "D:\SOM\Unsloth\models" %%F in (mtp-NemoChonk*.gguf) do set "HELPER=%%F"
echo Model:   %MODEL%
echo Helper:  %HELPER%
echo.
echo   1 = without helper
echo   2 = with helper, llama.cpp decides where it goes
echo   3 = with helper on the card, all experts of Nano in the normal memory
echo   4 = like 3, but the experts of the helper are in the normal memory too
echo   5 = without helper, all experts in the normal memory ^(to compare with 3 and 4^)
echo   6 = with helper, all of it in the normal memory
echo   7 = like 5, but with room for 10 chats at the same time
choice /c 1234567 /m "Which way"
set "WAY=%errorlevel%"
set "DRAFT="
if not "%WAY%"=="1" if not "%WAY%"=="5" if not "%WAY%"=="7" if not defined HELPER (
  echo The helper file mtp-NemoChonk-...gguf is not on this laptop yet.
  pause
  exit /b 1
)
set "HELP=--model-draft "%HELPER%" --spec-type draft-mtp --spec-draft-n-max 3"
if "%WAY%"=="2" set "DRAFT=%HELP%"
if "%WAY%"=="3" set "DRAFT=%HELP% -ngld 99"
if "%WAY%"=="4" set "DRAFT=%HELP% -ngld 99 --cpu-moe-draft"
if "%WAY%"=="3" set "FIT=--fit off -ngl 99 --cpu-moe"
if "%WAY%"=="4" set "FIT=--fit off -ngl 99 --cpu-moe"
if "%WAY%"=="5" set "FIT=--fit off -ngl 99 --cpu-moe"
if "%WAY%"=="6" set "DRAFT=%HELP% -ngld 0"
if "%WAY%"=="6" set "FIT=--fit off -ngl 99 --cpu-moe"
if "%WAY%"=="7" set "FIT=--fit off -ngl 99 --cpu-moe"
if "%WAY%"=="7" set "SLOTS=10"
if "%WAY%"=="7" set "CTX=262144"
title Nano, way %WAY%
echo Slots:   %SLOTS%   Context: %CTX%   Threads: %THREADS%   Placement: %FIT%   Think budget: %THINK%

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%MODEL%" ^
  --host 0.0.0.0 --port 8086 --alias nemochonk ^
  --api-key %KEY% ^
  %FIT% %DRAFT% ^
  -t %THREADS% ^
  --parallel %SLOTS% --kv-unified -c %CTX% ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --jinja ^
  --reasoning-effort high ^
  --reasoning-budget %THINK% ^
  --reasoning-budget-message "Thinking time is over. Now act and use a tool." ^
  --metrics

echo.
echo Nano has ended. Exit code: %errorlevel%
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
