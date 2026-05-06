@echo off
REM Lanzador para entrenar SASQuaTCh con IMDb
REM Uso: run_imdb.bat [--epochs N] [--lr X] [--batch-size N] [--subsample N]
REM
REM NOTA: Ejecuta run_imdb.py que importa pennylane al principio
REM para evitar el segfault (STATUS_ACCESS_VIOLATION) de PennyLane
REM con circuitos de 10+ qubits.

cd /d "%~dp0"

REM Detectar que Python usar: .venv local o conda TFM_2
REM Usar .venv local si existe; si no, usar python del PATH (conda TFM_2)
set PYTHON=python
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe --version >nul 2>&1
    if not errorlevel 1 set PYTHON=.venv\Scripts\python.exe
)

%PYTHON% run_imdb.py %*

if errorlevel 1 (
    echo.
    echo Error: El entrenamiento fallo.
    pause
)
