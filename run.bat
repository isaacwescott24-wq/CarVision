@echo off
title inDrive Car Condition Classifier

echo 🚖 inDrive Car Condition Classifier
echo ====================================

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed. Please install Python 3.7 or higher.
    pause
    exit /b 1
)

REM Check if pip is installed
pip --version >nul 2>&1
if errorlevel 1 (
    echo ❌ pip is not installed. Please install pip.
    pause
    exit /b 1
)

echo 📦 Installing dependencies...
pip install torch torchvision streamlit pillow scikit-learn matplotlib numpy

REM Check if model exists
if not exist "model.pth" (
    echo ⚠️  Model file 'model.pth' not found.
    set /p response="Do you want to train the model first? (y/n): "
    if /i "%response%"=="y" (
        echo 🏃 Starting training...
        python train.py
    ) else (
        echo ⚠️  Continuing without trained model ^(will use random weights^)
    )
)

REM Create data directories if they don't exist
if not exist "data\train\clean_intact" mkdir "data\train\clean_intact"
if not exist "data\train\clean_damaged" mkdir "data\train\clean_damaged"
if not exist "data\train\dirty_intact" mkdir "data\train\dirty_intact"
if not exist "data\train\dirty_damaged" mkdir "data\train\dirty_damaged"
if not exist "data\val\clean_intact" mkdir "data\val\clean_intact"
if not exist "data\val\clean_damaged" mkdir "data\val\clean_damaged"
if not exist "data\val\dirty_intact" mkdir "data\val\dirty_intact"
if not exist "data\val\dirty_damaged" mkdir "data\val\dirty_damaged"
if not exist "data\test" mkdir "data\test"

echo 🚀 Starting Streamlit application...
echo 📱 Open your browser and go to: http://localhost:5000
echo 🛑 Press Ctrl+C to stop the application

REM Start the Streamlit application
streamlit run app.py --server.port 5000

pause
