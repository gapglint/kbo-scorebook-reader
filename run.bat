@echo off
rem run.bat --review
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
if exist %PY% (
  %PY% -c "import cv2, onnxruntime" 2>nul && goto run
  %PY% -c "import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,14))" 2>nul && goto install
  rmdir /s /q .venv
)
for %%v in (3.13 3.12 3.14 3.11) do (
  if not exist %PY% py -%%v -m venv .venv 2>nul
)
if not exist %PY% (
  python -c "import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,14))" 2>nul && python -m venv .venv
)
if not exist %PY% (
  echo Python 3.11 - 3.14 is needed. 파이썬 3.13을 설치하고 다시 실행하세요: https://www.python.org/downloads/
  set CODE=1
  goto end
)
:install
%PY% -m pip install -q --disable-pip-version-check -r requirements.txt || (
  set CODE=1
  goto end
)
:run
%PY% -m kbo_scorebook.work %*
set CODE=%ERRORLEVEL%
:end
if "%~1"=="" pause
exit /b %CODE%
