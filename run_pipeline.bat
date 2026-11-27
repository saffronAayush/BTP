@echo off
cd /d "%~dp0"
set "PYTHONPATH=%~dp0vendor;%PYTHONPATH%"
python download_data.py
if errorlevel 1 goto end
python pipeline.py
if errorlevel 1 goto end
python train_cnn.py
if errorlevel 1 goto end
:end
pause
