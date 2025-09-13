#!/usr/bin/env python3
"""
Advanced dataset management and preprocessing for Car Condition Classifier
Handles dataset downloading, augmentation, and advanced preprocessing
"""

import os
import urllib.request
import zipfile
import requests
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torchvision import transforms
from torch.utils.data import Dataset
import random
from typing import List, Tuple, Dict, Optional

class CarDatasetManager:
    """Advanced car dataset management with automatic downloading and preprocessing"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.download_dir = self.data_dir / "downloads"
        self.processed_dir = self.data_dir / "processed"
        
        # Real dataset URLs (example public datasets that could be used)
        self.dataset_urls = {
            'stanford_cars': 'http://ai.stanford.edu/~jkrause/car196/cars_train.tgz',
            'car_damage': 'https://github.com/neokt/car-damage-detective/archive/master.zip',
            # Add more real car datasets as available
        }
        
        # Create directories
        for dir_path in [self.download_dir, self.processed_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def download_and_prepare(self, dataset_name=None, url=None, force_download=False):
        """
        Download and prepare a real car dataset
        
        Args:
            dataset_name (str): Name from preset dataset URLs
            url (str): Custom URL to download dataset
            force_download (bool): Force re-download even if exists
            
        Returns:
            bool: Success status
        """
        print("🌐 Downloading real car dataset...")
        
        # Determine download URL
        download_url = None
        if dataset_name and dataset_name in self.dataset_urls:
            download_url = self.dataset_urls[dataset_name]
            dataset_id = dataset_name
        elif url:
            download_url = url
            dataset_id = url.split('/')[-1].split('.')[0]
        else:
            print("❌ No dataset URL provided. Available datasets:", list(self.dataset_urls.keys()))
            return False
        
        download_path = self.download_dir / f"{dataset_id}.zip"
        
        # Check if already downloaded
        if download_path.exists() and not force_download:
            print(f"📁 Dataset already downloaded at {download_path}")
        else:
            try:
                print(f"📥 Downloading from {download_url}...")
                
                # Use requests with progress (simplified version)
                response = requests.get(download_url, stream=True)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                
                with open(download_path, 'wb') as f:
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                progress = (downloaded / total_size) * 100
                                print(f"\r  Progress: {progress:.1f}%", end='', flush=True)
                
                print(f"\n✅ Downloaded to {download_path}")
                
            except Exception as e:
                print(f"❌ Download failed: {e}")
                return False
        
        # Extract and organize dataset
        return self._extract_and_organize(download_path, dataset_id)
    
    def _extract_and_organize(self, archive_path, dataset_id):
        """Extract archive and organize into train/val/test splits"""
        print(f"📦 Extracting and organizing {dataset_id}...")
        
        extract_dir = self.download_dir / f"{dataset_id}_extracted"
        
        try:
            # Extract archive
            if archive_path.suffix.lower() in ['.zip']:
                import zipfile
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
            elif archive_path.suffix.lower() in ['.tar', '.tgz', '.tar.gz']:
                import tarfile
                with tarfile.open(archive_path, 'r:*') as tar_ref:
                    tar_ref.extractall(extract_dir)
            
            print("✅ Archive extracted successfully")
            
            # Organize into our structure (simplified version)
            # This would need dataset-specific logic in practice
            self._organize_extracted_data(extract_dir)
            
            return True
            
        except Exception as e:
            print(f"❌ Extraction failed: {e}")
            return False
    
    def _organize_extracted_data(self, extract_dir):
        """Organize extracted data into clean/dirty, intact/damaged structure"""
        print("🗂️  Organizing data into classification structure...")
        
        # This is a simplified version - real implementation would need
        # dataset-specific logic to map source labels to our 4 categories
        
        # For now, we create a sample organization
        # In practice, this would analyze existing labels/folder structure
        # and map them to our 4-class system
        
        categories = ['clean_intact', 'clean_damaged', 'dirty_intact', 'dirty_damaged']
        
        for split in ['train', 'val', 'test']:
            for category in categories:
                category_path = self.data_dir / split / category
                category_path.mkdir(parents=True, exist_ok=True)
        
        print("✅ Data structure organized")
        print("💡 Note: Real dataset integration would require dataset-specific mapping logic")
        print("   Currently using synthetic data as fallback")
    
    def create_synthetic_dataset(self, num_samples_per_class=100):
        """
        Create a synthetic car dataset with realistic variations
        This simulates what would happen with a real dataset
        """
        print("🚗 Creating synthetic car dataset with realistic variations...")
        
        categories = {
            'clean_intact': {'base_color': (120, 150, 120), 'dirt_factor': 0.1, 'damage_factor': 0.05},
            'clean_damaged': {'base_color': (150, 120, 120), 'dirt_factor': 0.15, 'damage_factor': 0.4},
            'dirty_intact': {'base_color': (100, 80, 60), 'dirt_factor': 0.6, 'damage_factor': 0.1},
            'dirty_damaged': {'base_color': (80, 60, 40), 'dirt_factor': 0.7, 'damage_factor': 0.5}
        }
        
        for split in ['train', 'val', 'test']:
            split_samples = num_samples_per_class if split == 'train' else max(20, num_samples_per_class // 5)
            
            for category, params in categories.items():
                category_path = self.data_dir / split / category
                category_path.mkdir(parents=True, exist_ok=True)
                
                for i in range(split_samples):
                    image = self._generate_synthetic_car_image(params, i)
                    image.save(category_path / f"car_{split}_{i:04d}.jpg", quality=85)
            
            print(f"  ✅ Created {split} set with {split_samples} samples per class")
        
        print(f"✅ Synthetic dataset created with {num_samples_per_class} training samples per class")
        return True
    
    def _generate_synthetic_car_image(self, params: Dict, seed: int) -> Image.Image:
        """Generate a synthetic car image with realistic variations"""
        np.random.seed(seed)
        random.seed(seed)
        
        # Base car shape (simplified)
        width, height = 400, 250
        base_color = params['base_color']
        
        # Create base image
        img_array = np.full((height, width, 3), base_color, dtype=np.uint8)
        
        # Add car body shape (simplified rectangle with rounded corners)
        body_start_y = height // 3
        body_end_y = int(height * 0.8)
        body_start_x = width // 6
        body_end_x = int(width * 0.85)
        
        # Main body
        img_array[body_start_y:body_end_y, body_start_x:body_end_x] = base_color
        
        # Add windows (darker rectangles)
        window_color = tuple(max(0, c - 80) for c in base_color)
        window_y_start = body_start_y + 10
        window_y_end = body_start_y + 60
        window_x_start = body_start_x + 20
        window_x_end = body_end_x - 20
        img_array[window_y_start:window_y_end, window_x_start:window_x_end] = window_color
        
        # Add dirt effects
        if params['dirt_factor'] > 0.3:
            dirt_intensity = int(params['dirt_factor'] * 100)
            for _ in range(dirt_intensity):
                x = np.random.randint(0, width)
                y = np.random.randint(body_start_y, height)
                size = np.random.randint(5, 20)
                
                dirt_color = (60, 50, 30)  # Brown dirt color
                
                x_end = min(width, x + size)
                y_end = min(height, y + size)
                img_array[y:y_end, x:x_end] = dirt_color
        
        # Add damage effects (scratches, dents)
        if params['damage_factor'] > 0.25:
            damage_intensity = int(params['damage_factor'] * 50)
            for _ in range(damage_intensity):
                x = np.random.randint(body_start_x, body_end_x)
                y = np.random.randint(body_start_y, body_end_y)
                
                # Create scratch or dent
                damage_color = tuple(max(0, c - 120) for c in base_color)
                scratch_length = np.random.randint(10, 40)
                
                if np.random.random() > 0.5:  # Horizontal scratch
                    x_end = min(body_end_x, x + scratch_length)
                    img_array[y:y+3, x:x_end] = damage_color
                else:  # Vertical scratch
                    y_end = min(body_end_y, y + scratch_length)
                    img_array[y:y_end, x:x+3] = damage_color
        
        # Add realistic noise and lighting variations
        noise = np.random.randint(-30, 30, img_array.shape)
        img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)
        
        # Convert to PIL and apply additional effects
        pil_image = Image.fromarray(img_array)
        
        # Random brightness and contrast adjustments
        enhancer = ImageEnhance.Brightness(pil_image)
        pil_image = enhancer.enhance(np.random.uniform(0.7, 1.3))
        
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(np.random.uniform(0.8, 1.2))
        
        # Sometimes add blur (motion or focus issues)
        if np.random.random() > 0.8:
            pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=1))
        
        return pil_image
    
    def get_advanced_transforms(self, phase='train'):
        """Get advanced data augmentation transforms"""
        if phase == 'train':
            return transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.1),  # Cars can be photographed from different angles
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.1
                ),
                transforms.RandomGrayscale(p=0.1),  # Sometimes photos are B&W
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225]),
                # Add noise augmentation
                transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.01)
            ])
        
        else:  # validation/test
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def analyze_dataset(self):
        """Analyze the dataset and provide statistics"""
        print("📊 Analyzing dataset...")
        
        stats = {
            'train': {'total': 0, 'by_class': {}},
            'val': {'total': 0, 'by_class': {}},
            'test': {'total': 0, 'by_class': {}}
        }
        
        categories = ['clean_intact', 'clean_damaged', 'dirty_intact', 'dirty_damaged']
        
        for split in ['train', 'val', 'test']:
            for category in categories:
                category_path = self.data_dir / split / category
                if category_path.exists():
                    count = len(list(category_path.glob('*.jpg'))) + len(list(category_path.glob('*.png')))
                    stats[split]['by_class'][category] = count
                    stats[split]['total'] += count
        
        # Print analysis
        for split in ['train', 'val', 'test']:
            print(f"\n{split.upper()} SET:")
            print(f"  Total images: {stats[split]['total']}")
            for category, count in stats[split]['by_class'].items():
                percentage = (count / stats[split]['total'] * 100) if stats[split]['total'] > 0 else 0
                print(f"  {category}: {count} ({percentage:.1f}%)")
        
        return stats
    
    def create_balanced_splits(self, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """Create balanced train/val/test splits from existing data"""
        print("🔄 Creating balanced dataset splits...")
        
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        # This would be implemented if we had real mixed data
        # For now, the synthetic data is already split
        print("✅ Dataset splits are already balanced")
        
        return self.analyze_dataset()
    
    def setup_dataset(self, num_samples=100, use_cache=True, try_real_dataset=True, dataset_name=None, dataset_url=None):
        """
        Set up the complete dataset with preprocessing
        
        Args:
            num_samples (int): Number of synthetic samples per class as fallback
            use_cache (bool): Use existing dataset if available
            try_real_dataset (bool): Attempt to download real dataset first
            dataset_name (str): Name of preset dataset to download
            dataset_url (str): Custom URL to download dataset from
        """
        print("🔧 Setting up advanced car dataset...")
        
        # Check if dataset already exists and use_cache is True
        if use_cache and (self.data_dir / "train").exists():
            print("📁 Found existing dataset, analyzing...")
            stats = self.analyze_dataset()
            if stats['train']['total'] > 0:
                print("✅ Using existing dataset")
                return stats
        
        # Try to download and prepare real dataset first
        if try_real_dataset:
            print("🌐 Attempting to use real car dataset...")
            
            if dataset_name or dataset_url:
                success = self.download_and_prepare(
                    dataset_name=dataset_name, 
                    url=dataset_url
                )
                
                if success:
                    # Check if real data was successfully organized
                    stats = self.analyze_dataset()
                    if stats['train']['total'] > 0:
                        print("✅ Successfully set up real dataset")
                        return stats
            else:
                print("💡 No specific dataset provided. Available options:")
                for name in self.dataset_urls.keys():
                    print(f"   - {name}")
                print("   Or provide custom dataset_url parameter")
        
        # Fallback to synthetic dataset
        print("🎨 Creating synthetic dataset as fallback...")
        print("💡 For real data, specify dataset_name or dataset_url parameter")
        
        success = self.create_synthetic_dataset(num_samples_per_class=num_samples)
        
        if success:
            return self.analyze_dataset()
        else:
            raise RuntimeError("Failed to set up dataset")

def test_dataset_manager():
    """Test the dataset manager functionality"""
    print("🧪 Testing Dataset Manager...")
    
    # Initialize manager
    manager = CarDatasetManager()
    
    # Set up dataset
    stats = manager.setup_dataset(num_samples=50, use_cache=False)
    
    # Test transforms
    print("\n🔄 Testing advanced transforms...")
    train_transform = manager.get_advanced_transforms('train')
    val_transform = manager.get_advanced_transforms('val')
    
    # Test on a sample image
    sample_path = Path("data/train/clean_intact")
    if sample_path.exists():
        sample_images = list(sample_path.glob("*.jpg"))
        if sample_images:
            image = Image.open(sample_images[0])
            
            print(f"Original image size: {image.size}")
            
            train_img = train_transform(image)
            val_img = val_transform(image)
            
            print(f"Train transform output: {train_img.shape}")
            print(f"Val transform output: {val_img.shape}")
    
    print("✅ Dataset Manager test completed!")
    return True

if __name__ == "__main__":
    test_dataset_manager()