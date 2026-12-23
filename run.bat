@echo off
rem run.bat --review
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || goto end
)
.venv\Scripts\python.exe -c "import cv2, onnxruntime" 2>nul || .venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto end
.venv\Scripts\python.exe -m kbo_scorebook.work %*
:end
if "%~1"=="" pause
