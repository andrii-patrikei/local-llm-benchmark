@echo off
REM Machine: LAPTOP (Windows). Copy to D:\LLMs\servers\ and double-click.
REM Starts the LEAD researcher (Nemotron 3.5 Bolt 74B-A9B) in system RAM, CPU only,
REM so it does not take VRAM from the researcher swarm on port 8080.
REM Keep the window open while the agents run.
REM The key is read from D:\LLMs\servers\llm_key.txt (one line, same key as on the PC).
REM
REM The script finds the plain IQ2_XXS download (NVIDIA's 24GB 2-bit build) by itself,
REM from Unsloth's or NVIDIA's repo, skipping UD- quants. To use another file, set LEAD by hand
REM below the search. THREADS defaults to half the logical CPUs (= physical cores with SMT).
REM If this llama-server does not know --device, replace "--device none" with "-ngl 0".

set "PATH=D:\SOM\Unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;%PATH%"
set /p KEY=<"D:\LLMs\servers\llm_key.txt"
set /a THREADS=%NUMBER_OF_PROCESSORS%/2

set "LEAD="
call :find "D:\SOM\Unsloth\models\hub\models--unsloth--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF"
call :find "D:\SOM\Unsloth\models\hub\models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF"
REM set "LEAD=D:\path\to\your-file.gguf"
if not defined LEAD (
  echo Bolt 74B IQ2_XXS .gguf not found. Set LEAD in this file to the full path and run again.
  pause
  exit /b 1
)
echo Model:   %LEAD%
echo Threads: %THREADS%

"D:\SOM\Unsloth\studio\llama.cpp\build\bin\Release\llama-server.exe" ^
  -m "%LEAD%" ^
  --host 0.0.0.0 --port 8084 --alias lead ^
  --api-key %KEY% ^
  --device none ^
  -t %THREADS% ^
  --parallel 1 -c 32768 ^
  --flash-attn on ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --jinja ^
  --metrics

pause
exit /b

REM Search one folder (FOR /R cannot take its root from a variable, so pushd into it).
:find
if not exist "%~1" exit /b
pushd "%~1"
for /r %%F in (*IQ2_XXS*.gguf) do (
  echo %%~nxF| findstr /i "UD- mmproj" >nul || (
    echo %%~nxF| findstr /i /r "0000[2-9]-of-" >nul || set "LEAD=%%F"
  )
)
popd
exit /b
