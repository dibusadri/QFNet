@echo off
REM Lanzador para entrenar SASQuaTCh con IMDb
REM Uso: run_imdb.bat [--epochs N] [--lr X] [--batch-size N] [--subsample N]
REM
REM NOTA: Ejecuta run_imdb.py que importa pennylane al principio
REM para evitar el segfault (STATUS_ACCESS_VIOLATION) de PennyLane
REM con circuitos de 10+ qubits.

cd /d "%~dp0"

.venv\Scripts\python.exe run_imdb.py %*

if errorlevel 1 (
    echo.
    echo Error: El entrenamiento fallo.
    pause
)
