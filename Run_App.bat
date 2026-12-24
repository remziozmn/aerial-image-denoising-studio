@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
) else (
    python main.py %*
)
if errorlevel 1 (
    echo The application could not start. Check the message above.
    echo If Python or packages are missing, run Setup.bat in this folder.
    popd
    pause
    exit /b 1
)
popd
exit /b 0
