@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "LOG=data\live\805b785bbeb14a93997e5038ff121f7c.jsonl"
if not exist "%PY%" (
    echo Python environment missing. See README.md.
    goto failed
)
if not exist "%LOG%" (
    echo Training recording missing. See docs\DEMO_TR.md.
    goto failed
)
echo Press any key in the image window to advance. Esc closes the demo.
"%PY%" -B -m bridge.chip_demo "%LOG%" --show 0
if errorlevel 1 goto failed
exit /b 0

:failed
pause
exit /b 1
