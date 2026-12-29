@echo off
REM Machine: LAPTOP (Windows). The everyday chat: a small model here, and Muse on the PC for hard jobs (everyday\README.md).
REM Double-click. A second window opens for the model. Leave both open, close both when you are done.
cd /d "%~dp0"
curl.exe -s -o nul --max-time 3 http://127.0.0.1:8080/health
if errorlevel 1 start "Everyday model" cmd /c servers\laptop\start_everyday.bat

set "PY=python"
%PY% -c "import sys" >nul 2>nul || set "PY=py"
%PY% -c "import sys" >nul 2>nul || set PY="%USERPROFILE%\anaconda3\python.exe"
%PY% everyday\server.py %*
pause
