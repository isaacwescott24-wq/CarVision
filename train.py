import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
import numpy as np
import os
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from model import CarConditionClassifier
from dataset_manager import CarDatasetManager

class CarDataset(Dataset):
    """
    Custom dataset for car condition classification
    Assumes directory structure: data/train/{clean_intact, clean_damaged, dirty_intact, dirty_damaged}
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Define label mapping
        # clean_intact: [1, 1], clean_damaged: [1, 0], dirty_intact: [0, 1], dirty_damaged: [0, 0]
        label_mapping = {
            'clean_intact': [1, 1],
            'clean_damaged': [1, 0], 
            'dirty_intact': [0, 1],
            'dirty_damaged': [0, 0]
        }
        
        # Load images and labels
        for class_name, label in label_mapping.items():
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        from PIL import Image
        
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')
        label = torch.FloatTensor(self.labels[idx])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data_transforms():
    """
    Get data transforms for training and validation (deprecated - use dataset_manager)
    """
    print("⚠️  Using deprecated transforms. Consider using CarDatasetManager.get_advanced_transforms()")
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def calculate_metrics(outputs, targets):
    """
    Calculate accuracy and F1-score for multi-label classification
    """
    predictions = (torch.sigmoid(outputs) > 0.5).float()
    
    # Convert to numpy for sklearn metrics
    predictions_np = predictions.cpu().numpy()
    targets_np = targets.cpu().numpy()
    
    # Calculate metrics for each label
    accuracies = []
    f1_scores = []
    
    for i in range(predictions_np.shape[1]):
        acc = accuracy_score(targets_np[:, i], predictions_np[:, i])
        f1 = f1_score(targets_np[:, i], predictions_np[:, i], average='binary', zero_division=0)
        accuracies.append(acc)
        f1_scores.append(f1)
    
    return np.mean(accuracies), np.mean(f1_scores)

def train_model(use_advanced_dataset=True, num_samples=100):
    """
    Main training function with advanced dataset management
    
    Args:
        use_advanced_dataset (bool): Use advanced dataset manager with synthetic data
        num_samples (int): Number of samples per class for synthetic data
    """
    print("🚗 Starting Advanced Car Condition Classifier Training")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if use_advanced_dataset:
        # Initialize advanced dataset manager
        print("📊 Setting up advanced dataset with preprocessing...")
        dataset_manager = CarDatasetManager()
        
        # Set up dataset (will create synthetic data if needed)
        stats = dataset_manager.setup_dataset(num_samples=num_samples, use_cache=True)
        
        # Use advanced transforms
        train_transform = dataset_manager.get_advanced_transforms('train')
        val_transform = dataset_manager.get_advanced_transforms('val')
        
        print("✅ Using advanced dataset management with enhanced augmentation")
    else:
        # Fallback to basic transforms
        train_transform, val_transform = get_data_transforms()
    
    # Create datasets
    train_dataset = CarDataset('data/train', transform=train_transform)
    val_dataset = CarDataset('data/val', transform=val_transform)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    if len(train_dataset) == 0:
        print("⚠️  No training data found! Please add images to data/train/ directory")
        print("Expected structure: data/train/{clean_intact, clean_damaged, dirty_intact, dirty_damaged}")
        return
    
    # Create data loaders (reduced workers to avoid memory issues)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Initialize model
    model = CarConditionClassifier(num_labels=2)
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # Training loop
    num_epochs = 5
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 20)
        
        # Training phase
        model.train()
        running_loss = 0.0
        all_outputs = []
        all_targets = []
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            all_outputs.append(outputs.detach())
            all_targets.append(targets)
            
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        # Calculate training metrics
        train_loss = running_loss / len(train_loader)
        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        train_acc, train_f1 = calculate_metrics(all_outputs, all_targets)
        
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        # Validation phase
        if len(val_dataset) > 0:
            model.eval()
            val_running_loss = 0.0
            val_outputs = []
            val_targets = []
            
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                    val_running_loss += loss.item()
                    val_outputs.append(outputs)
                    val_targets.append(targets)
            
            val_loss = val_running_loss / len(val_loader)
            val_outputs = torch.cat(val_outputs)
            val_targets = torch.cat(val_targets)
            val_acc, val_f1 = calculate_metrics(val_outputs, val_targets)
            
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
        else:
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
            print("No validation data available")
    
    # Save model
    torch.save(model.state_dict(), 'model.pth')
    print(f"\n✅ Model saved as model.pth")
    
    # Plot training curves if matplotlib is available
    try:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss')
        if val_losses:
            plt.plot(val_losses, label='Val Loss')
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Train Accuracy')
        if val_accuracies:
            plt.plot(val_accuracies, label='Val Accuracy')
        plt.title('Training Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('training_curves.png')
        plt.show()
        print("Training curves saved as training_curves.png")
    except:
        print("Could not plot training curves (matplotlib not available)")

if __name__ == "__main__":
    train_model()
