@echo off
echo Installing Road Traffic Accident Prediction Application
echo =====================================================

echo Installing Python packages...
pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo Error installing packages. Please check your Python installation.
    pause
    exit /b 1
)

echo.
echo Installation completed successfully!
echo.
echo To run the application:
echo   python app.py
echo.
echo Then open http://localhost:5000 in your browser
echo.
pause
