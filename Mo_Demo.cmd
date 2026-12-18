@echo off
setlocal
set "DEMO_PYTHON=%~dp0..\Mlops\.venv\Scripts\python.exe"
if exist "%DEMO_PYTHON%" (
    "%DEMO_PYTHON%" -X utf8 "%~dp0src\desktop_app.py" %*
) else (
    py -3 -X utf8 "%~dp0src\desktop_app.py" %*
)
if errorlevel 1 pause
