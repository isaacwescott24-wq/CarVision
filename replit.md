# inDrive Car Condition Classifier

## Overview

This project is a multi-label image classification system developed for the inDrive Hackathon. The system analyzes car photos to determine two key conditions: cleanliness (clean/dirty) and integrity (intact/damaged). Built using PyTorch for deep learning with ResNet18 as the backbone model and Streamlit for the web interface, it provides real-time car condition assessment through transfer learning techniques.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Web Application**: Provides a user-friendly interface for image upload and prediction display
- **Custom CSS Styling**: Implements inDrive brand colors and responsive design elements
- **Real-time Prediction Display**: Shows classification results with confidence scores and visual indicators

### Machine Learning Architecture
- **Transfer Learning Approach**: Utilizes pre-trained ResNet18 as the backbone model for feature extraction
- **Multi-label Classification**: Custom classifier head that outputs two binary predictions simultaneously
- **Model Structure**: 
  - ResNet18 backbone (pre-trained on ImageNet)
  - Modified final layer for 2-class multi-label output
  - Sigmoid activation for independent label predictions

### Data Processing Pipeline
- **Image Preprocessing**: Standard ImageNet normalization and resizing to 224x224 pixels
- **Custom Dataset Class**: Handles multi-label data structure with four combined categories:
  - clean_intact: [1, 1]
  - clean_damaged: [1, 0] 
  - dirty_intact: [0, 1]
  - dirty_damaged: [0, 0]

### Training Infrastructure
- **Custom Training Loop**: Implements multi-label loss calculation and evaluation metrics
- **Performance Metrics**: Tracks accuracy and F1-score for both individual labels and combined predictions
- **Model Persistence**: Checkpoint saving and loading functionality for trained models

## External Dependencies

### Core ML Libraries
- **PyTorch**: Deep learning framework for model training and inference
- **torchvision**: Pre-trained models and image transformations
- **PIL (Pillow)**: Image processing and manipulation

### Web Framework
- **Streamlit**: Web application framework for the user interface

### Data Science Tools
- **NumPy**: Numerical computations and array operations
- **scikit-learn**: Evaluation metrics (accuracy_score, f1_score)
- **matplotlib**: Training visualization and plotting (development use)

### Model Dependencies
- **Pre-trained ResNet18**: ImageNet-trained backbone model from torchvision.models
- **Standard ImageNet Statistics**: For input normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])