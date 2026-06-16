@echo off
echo ========================================
echo Cyberbullying Detection System
echo ========================================
echo.

cd /d "%~dp0"

set "API_HOST=127.0.0.1"
if not defined API_PORT set "API_PORT=8001"
set "API_BASE_URL=http://%API_HOST%:%API_PORT%"

echo Activating virtual environment...
call "..\.venv\Scripts\activate.bat"

echo Starting API Server at %API_BASE_URL% ...
start "API Server" cmd /c "call ..\.venv\Scripts\activate.bat && python api.py"

echo Dashboard will be available at: http://%API_HOST%:8501
echo API Documentation at: %API_BASE_URL%/docs
echo.

streamlit run dashboard.py --server.port 8501 --server.address %API_HOST%
