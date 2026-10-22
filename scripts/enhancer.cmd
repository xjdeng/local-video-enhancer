@echo off
setlocal DisableDelayedExpansion
if not defined ENHANCER_HOME for %%I in ("%~dp0..") do set "ENHANCER_HOME=%%~fI"
set "ENHANCER_PYTHON=%ENHANCER_HOME%\.venv\Scripts\python.exe"
if not exist "%ENHANCER_PYTHON%" (
    echo ERROR: Enhancer Python was not found at "%ENHANCER_PYTHON%". 1>&2
    echo Run setup.ps1 in the project directory or set ENHANCER_HOME to its location. 1>&2
    exit /b 1
)
if "%~1"=="" goto help
"%ENHANCER_PYTHON%" -m enhancer %*
exit /b %errorlevel%

:help
"%ENHANCER_PYTHON%" -m enhancer --help
exit /b %errorlevel%
