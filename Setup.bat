@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto install
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
    if errorlevel 1 goto error
    goto install
)
python -c "import sys; assert sys.version_info >= (3,12) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .venv
if errorlevel 1 goto error
:install
"%VENV_PY%" -c "import sys; assert sys.version_info >= (3,12) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto missing
"%VENV_PY%" -m pip install --disable-pip-version-check --timeout 180 -r requirements.txt
if errorlevel 1 goto error
"%VENV_PY%" -m pip check
if errorlevel 1 goto error
"%VENV_PY%" scripts\prepare_samples.py
if errorlevel 1 goto error
echo Setup complete. Start Aerial Image Denoising Studio with Run_App.bat.
popd
if /i not "%~1"=="--no-pause" pause
exit /b 0

:missing
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/ and enable PATH.
echo If .venv already exists, check its Python version or set up a fresh copy of the project.
goto failed
:error
echo Setup failed. Check the message above, your network and Python version.
:failed
popd
if /i not "%~1"=="--no-pause" pause
exit /b 1
