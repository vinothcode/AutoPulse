@echo off
if exist "%~dp0.venv\Scripts\streamlit.exe" (
  "%~dp0.venv\Scripts\streamlit.exe" run "%~dp0app.py"
) else (
  streamlit run "%~dp0app.py"
)
