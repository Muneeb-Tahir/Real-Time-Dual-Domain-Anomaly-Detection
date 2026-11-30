@echo off
setlocal
title VectoGuard-PK — Interactive Classroom Live Demo & Real-Time Pipeline Visualizer
echo ============================================================================
echo   VectoGuard-PK — Interactive Classroom Live Demo ^& Examiner Mode
echo   Launching Streamlit Dashboard on http://localhost:8501 ...
echo ============================================================================
cd /d "%~dp0"

set "STREAMLIT_BIN="
if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\Scripts\streamlit.exe" set "STREAMLIT_BIN=%CONDA_PREFIX%\Scripts\streamlit.exe"
)
if not defined STREAMLIT_BIN (
    if exist "%USERPROFILE%\anaconda3\envs\vectoguard\Scripts\streamlit.exe" set "STREAMLIT_BIN=%USERPROFILE%\anaconda3\envs\vectoguard\Scripts\streamlit.exe"
)
if not defined STREAMLIT_BIN (
    if exist "%USERPROFILE%\miniconda3\envs\vectoguard\Scripts\streamlit.exe" set "STREAMLIT_BIN=%USERPROFILE%\miniconda3\envs\vectoguard\Scripts\streamlit.exe"
)
if not defined STREAMLIT_BIN (
    for /f "delims=" %%I in ('where streamlit 2^>nul') do (
        if not defined STREAMLIT_BIN set "STREAMLIT_BIN=%%I"
    )
)

if defined STREAMLIT_BIN (
    "%STREAMLIT_BIN%" run dashboard/app.py
) else (
    python -m streamlit run dashboard/app.py
)
pause
endlocal
