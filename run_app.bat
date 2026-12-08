@echo off
REM Starts the Streamlit chat app using THIS project's virtual environment (.venv),
REM so it never accidentally picks up Anaconda's Python/Streamlit.
REM Double-click this file, or run it from any terminal.
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app.py
pause
