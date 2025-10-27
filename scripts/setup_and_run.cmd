@echo off
REM setup_and_run.cmd - Windows orchestration script for Railway project
REM Usage: Open cmd.exe, navigate to repository root and run: setup_and_run.cmd

setlocal enabledelayedexpansion

REM Use script directory as working directory
cd /d "%~dp0"

echo ===========================================
echo Railway project setup and run script
echo ===========================================

REM 1) Install dependencies
if not exist "requirements.txt" (
  echo ERROR: requirements.txt not found in %cd%
  echo Please create a requirements.txt listing project dependencies (fastapi, uvicorn, tensorflow, pandas, scikit-learn, joblib, pydantic, etc.)
  exit /b 1
)

echo Installing dependencies from requirements.txt ...
python -m pip install --upgrade pip
python -m pip install -r "requirements.txt"
if errorlevel 1 (
  echo ERROR: Failed to install dependencies.
  exit /b 2
)

echo.

echo 2) Train the model (this will run pipeline.py)
if not exist "railway_model\pipeline.py" (
  echo ERROR: railway_model\pipeline.py not found.
  exit /b 3
)

python "railway_model\pipeline.py"
if errorlevel 1 (
  echo ERROR: Training pipeline (pipeline.py) failed.
  exit /b 4
)

echo.

echo 3) Verifying model artifacts in models\ directory
if not exist "models\preprocessor.joblib" (
  echo ERROR: models\preprocessor.joblib not found.
  exit /b 5
) else (
  echo OK: Found models\preprocessor.joblib
)

if not exist "models\feature_cols.json" (
  echo ERROR: models\feature_cols.json not found.
  exit /b 6
) else (
  echo OK: Found models\feature_cols.json
)

if not exist "models\railway_multihead\saved_model.pb" (
  echo WARNING: models\railway_multihead\saved_model.pb not found. Checking folder existence...
  if not exist "models\railway_multihead\" (
    echo ERROR: models\railway_multihead directory not found.
    exit /b 7
  ) else (
    echo WARNING: models\railway_multihead exists but saved_model.pb not found. Ensure a SavedModel was exported there.
  )
) else (
  echo OK: Found SavedModel at models\railway_multihead\saved_model.pb
)

echo.

echo 4) Run local prediction check (will validate output ranges)
if not exist "railway_model\check_prediction.py" (
  echo ERROR: railway_model\check_prediction.py not found.
  exit /b 8
)

python "railway_model\check_prediction.py"
if errorlevel 1 (
  echo ERROR: Prediction check failed. See output above for details.
  exit /b 9
)

echo.

echo 5) Starting FastAPI server with Uvicorn on port 5000
REM Start server in a new cmd window so this script can finish and the server keeps running
start "Railway API" cmd /k "python -m uvicorn railway_model.api:app --host 0.0.0.0 --port 5000"
if errorlevel 1 (
  echo ERROR: Failed to start Uvicorn server.
  exit /b 10
)

echo.

echo The API should be running in a new window. Visit:
echo    http://127.0.0.1:5000/docs

echo If the docs page does not load, check the server window for errors and ensure port 5000 is free.

echo.

echo Script completed successfully.
endlocal
exit /b 0
