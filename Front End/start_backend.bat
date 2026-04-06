@echo off
echo ========================================
echo Starting Anesthesia Recovery Time API
echo ========================================
echo.

cd backend

echo Checking if models exist...
if not exist "models\best_model.pkl" (
    echo.
    echo ERROR: Models not found!
    echo Please train models first by running:
    echo   python train_models.py
    echo.
    pause
    exit /b 1
)

echo Models found. Starting server...
echo.
echo Server will run on http://localhost:5000
echo Press Ctrl+C to stop the server
echo.

python app.py

pause
