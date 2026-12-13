@echo off
setlocal
set "DEMO_PYTHON=%~dp0..\Mlops\.venv\Scripts\python.exe"
if exist "%DEMO_PYTHON%" (
    "%DEMO_PYTHON%" "%~dp0desktop_app.py" %*
) else (
    py -3 "%~dp0desktop_app.py" %*
)
if errorlevel 1 pause
