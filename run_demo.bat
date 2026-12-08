@echo off
REM NETRA-DR v1.0 - local demo launcher (Windows).
REM Creates .venv on first run, installs the pinned runtime dependencies,
REM checks the model artifacts, then starts the web demo on http://127.0.0.1:5000
REM Usage: run_demo.bat      (set PYTHON=C:\path\to\python.exe to choose an interpreter)
setlocal
cd /d "%~dp0"

if "%PYTHON%"=="" (
    where py >nul 2>&1 && (set "PYTHON=py -3") || (set "PYTHON=python")
)
%PYTHON% -c "import sys; v=sys.version_info; sys.exit(0 if (3,10)<=v[:2]<=(3,13) else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10-3.13 is required and was not found as "%PYTHON%". Verified on 3.13.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    %PYTHON% -m venv .venv
    if errorlevel 1 ( echo [ERROR] Could not create .venv & exit /b 1 )
)
set "VPY=.venv\Scripts\python.exe"

echo [2/3] Installing pinned dependencies (requirements.txt) ...
"%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. See the pip output above.
    exit /b 1
)

echo [3/3] Checking model artifacts ...
"%VPY%" scripts\smoke_test.py --quick
if errorlevel 1 (
    echo [ERROR] Artifact check failed - see above.
    exit /b 1
)

"%VPY%" app\app.py
endlocal
