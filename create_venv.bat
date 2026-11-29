@echo off
setlocal
set "VENV_DIR=%~dp0.venv_raev"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
if exist "%VENV_PY%" goto install

py -3.10 -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))" >nul 2>&1
if not errorlevel 1 (
    py -3.10 -m venv "%VENV_DIR%"
    if errorlevel 1 exit /b 1
    goto install
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))" >nul 2>&1
if errorlevel 1 (
    echo Python 3.10 is required. Install it or add it to PATH. 1>&2
    exit /b 1
)
python -m venv "%VENV_DIR%"
if errorlevel 1 exit /b 1

:install
"%VENV_PY%" -c "import sys; print(sys.executable, sys.version); sys.exit(sys.version_info[:2] != (3, 10) or sys.prefix == sys.base_prefix)"
if errorlevel 1 (
    echo Expected a working Python 3.10 virtual environment in "%VENV_DIR%". 1>&2
    exit /b 1
)
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 exit /b 1
"%VENV_PY%" -c "import torch, numpy, cv2, matplotlib.pyplot, PIL.Image, tqdm"
if errorlevel 1 exit /b 1
type nul > "%VENV_DIR%\.raev-ready"
exit /b %errorlevel%
