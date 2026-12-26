@echo off
cd /d "%~dp0"
set "PYTHON_EXE=C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python 3.12 was not found at:
    echo   %PYTHON_EXE%
    echo Please update PYTHON_EXE inside run.bat.
    pause
    exit /b 1
)

if not exist "artifacts\churn_mlp.pt" (
    echo [INFO] Trained model not found. Running train.py first...
    "%PYTHON_EXE%" train.py
    if errorlevel 1 (
        echo [ERROR] Training failed.
        pause
        exit /b 1
    )
)

echo [INFO] Starting Customer Retention AI (Pure MLP) at http://127.0.0.1:8000
echo [INFO] Press Ctrl+C to stop the server.
echo.

start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
"%PYTHON_EXE%" app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Server stopped with an error.
    pause
    exit /b 1
)
