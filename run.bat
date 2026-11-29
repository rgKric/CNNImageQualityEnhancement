@echo off
setlocal
set "VENV_PY=%~dp0.venv_raev\Scripts\python.exe"
if not exist "%VENV_PY%" goto setup
if exist "%~dp0.venv_raev\.raev-ready" goto train
:setup
call "%~dp0create_venv.bat"
if errorlevel 1 exit /b 1
:train
"%VENV_PY%" "%~dp0qecnn_new.py" --train --model new --context --rot90 --max_epochs 10
exit /b %errorlevel%
