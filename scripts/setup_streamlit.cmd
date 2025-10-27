@echo off
echo ================================================
echo Railway Booking Predictor - Setup Script
echo ================================================
echo.
echo This script will:
echo 1. Install required Python packages
echo 2. Check if model exists
echo 3. Provide next steps
echo.
pause
echo.

echo [1/3] Installing dependencies...
echo.
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Failed to install dependencies!
    echo Please check your Python installation.
    pause
    exit /b 1
)

echo.
echo [2/3] Checking for trained model...
echo.

if exist "models\railway_multihead\saved_model.pb" (
    echo SUCCESS: Model found!
    echo.
    echo [3/3] Setup complete!
    echo.
    echo ================================================
    echo Next Steps:
    echo ================================================
    echo.
    echo To run the Streamlit UI:
    echo   run_streamlit.cmd
    echo.
    echo OR
    echo   streamlit run streamlit_app.py
    echo.
    echo The app will open in your browser at http://localhost:8501
    echo ================================================
) else (
    echo WARNING: Model not found!
    echo.
    echo [3/3] You need to train the model first.
    echo.
    echo ================================================
    echo Next Steps:
    echo ================================================
    echo.
    echo 1. Train the model (required):
    echo    python railway_model\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models
    echo.
    echo 2. After training, run the Streamlit UI:
    echo    run_streamlit.cmd
    echo.
    echo ================================================
)

echo.
pause
