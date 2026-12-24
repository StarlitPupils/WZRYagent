@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -X utf8 start.py %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Check Python 3.11+ and dependencies in README.md.
if "%~1"=="" pause
exit /b %rc%
