@echo off
cd /d "%~dp0"
set "PYTHONPATH=%~dp0vendor;%PYTHONPATH%"
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
pause
