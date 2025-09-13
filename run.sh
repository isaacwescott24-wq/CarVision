#!/bin/bash

# inDrive Car Condition Classifier - Linux/macOS Launcher
echo "🚖 inDrive Car Condition Classifier"
echo "===================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.7 or higher."
    exit 1
fi

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is not installed. Please install pip."
    exit 1
fi

echo "📦 Installing dependencies..."
pip3 install torch torchvision streamlit pillow scikit-learn matplotlib numpy

# Check if model exists
if [ ! -f "model.pth" ]; then
    echo "⚠️  Model file 'model.pth' not found."
    echo "Do you want to train the model first? (y/n)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        echo "🏃 Starting training..."
        python3 train.py
    else
        echo "⚠️  Continuing without trained model (will use random weights)"
    fi
fi

# Create data directories if they don't exist
mkdir -p data/train/clean_intact data/train/clean_damaged data/train/dirty_intact data/train/dirty_damaged
mkdir -p data/val/clean_intact data/val/clean_damaged data/val/dirty_intact data/val/dirty_damaged
mkdir -p data/test

echo "🚀 Starting Streamlit application..."
echo "📱 Open your browser and go to: http://localhost:5000"
echo "🛑 Press Ctrl+C to stop the application"

# Start the Streamlit application
streamlit run app.py --server.port 5000
