REM Title setup
title Master AI (MLFlow Tracking Server)

REM @echo off
REM Change to the desired directory

REM Activate the virtual environment
call E:\PROJECTS\VENV\venv-ai-server-fast-api\Scripts\activate_echo_off.bat

REM Run Tracking Server
mlflow server --backend-store-uri runs/mlflow --port 8080