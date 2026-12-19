@echo off
cd /d "%~dp0"
rem onnxruntime has no build for Python 3.15 yet
set PY=
for %%V in (3.11 3.12 3.13 3.14) do py -%%V -c "pass" >nul 2>nul && set PY=py -%%V
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2] not in ((3,11),(3,12),(3,13),(3,14)))" >nul 2>nul && set PY=python
if not defined PY (
  echo Python 3.11 - 3.14 is needed. Get 3.14 at https://www.python.org/downloads/windows/
  echo Tick "Add python.exe to PATH" while installing it, then run install.bat again.
  pause
  exit /b 1
)
if exist .venv\Scripts\python.exe .venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] not in ((3,11),(3,12),(3,13),(3,14)))" >nul 2>nul && goto ready
%PY% -m venv --clear .venv || goto failed
:ready
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
.venv\Scripts\python.exe configure.py || goto failed
pause
exit /b 0
:failed
echo.
echo Installation did not finish - see the message above.
pause
exit /b 1
