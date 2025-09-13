import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import os

class CarConditionClassifier(nn.Module):
    """
    ResNet18-based multi-label classifier for car condition detection.
    Outputs 2 labels: [clean/dirty, intact/damaged]
    """
    def __init__(self, num_labels=2):
        super(CarConditionClassifier, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=True)
        
        # Replace the final layer for multi-label classification
        # ResNet18 has 512 features in the last layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_labels)
        
    def forward(self, x):
        return self.backbone(x)

def get_transforms():
    """
    Get image preprocessing transforms for inference
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transform

def load_model(model_path='model.pth', device=None):
    """
    Load trained model from checkpoint
    
    Args:
        model_path (str): Path to the model checkpoint
        device: Device to load model on (cuda/cpu)
    
    Returns:
        model: Loaded PyTorch model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = CarConditionClassifier(num_labels=2)
    
    # Load checkpoint if exists
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using randomly initialized model")
    else:
        print(f"Model file {model_path} not found. Using randomly initialized model")
    
    model.to(device)
    model.eval()
    return model

def predict_image(model, image, device=None):
    """
    Make prediction on a single image
    
    Args:
        model: Trained PyTorch model
        image: PIL Image or path to image
        device: Device to run inference on
    
    Returns:
        predictions: Dictionary with predictions
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load and preprocess image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif not isinstance(image, Image.Image):
        raise ValueError("Image must be PIL Image or path string")
    
    transform = get_transforms()
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.sigmoid(outputs).cpu().numpy()[0]
    
    # Interpret predictions
    cleanliness_prob = probabilities[0]
    integrity_prob = probabilities[1]
    
    cleanliness = "Чистый" if cleanliness_prob > 0.5 else "Грязный"
    integrity = "Целый" if integrity_prob > 0.5 else "Битый"
    
    return {
        'cleanliness': {
            'label': cleanliness,
            'confidence': float(cleanliness_prob if cleanliness_prob > 0.5 else 1 - cleanliness_prob)
        },
        'integrity': {
            'label': integrity,
            'confidence': float(integrity_prob if integrity_prob > 0.5 else 1 - integrity_prob)
        }
    }
