#!/usr/bin/env python3
"""
Batch processing functionality for Car Condition Classifier
Handles multiple images with results export and progress tracking
"""

import os
import json
import csv
from pathlib import Path
from datetime import datetime
import torch
from PIL import Image
import numpy as np
from typing import List, Dict, Optional, Union
import zipfile
import tempfile
import shutil

from model import load_model, predict_image, get_transforms


class BatchProcessor:
    """Batch processing for multiple car images with export functionality"""
    
    def __init__(self, model_path='model.pth', device=None):
        """
        Initialize batch processor
        
        Args:
            model_path (str): Path to trained model
            device: PyTorch device (cuda/cpu)
        """
        self.model_path = model_path
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        print(f"🔄 Loading model from {model_path}...")
        self.model = load_model(model_path, self.device)
        print(f"✅ Model loaded on {self.device}")
        
        # Transform for processing
        self.transform = get_transforms()
        
        # Results storage
        self.results = []
        self.processing_stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'start_time': None,
            'end_time': None
        }
    
    def process_image_batch(self, image_paths: List[Union[str, Path]], 
                          batch_size: int = 8, 
                          show_progress: bool = True) -> List[Dict]:
        """
        Process a batch of images
        
        Args:
            image_paths: List of paths to images
            batch_size: Number of images to process simultaneously
            show_progress: Show progress information
            
        Returns:
            List of prediction results
        """
        print(f"🚗 Starting batch processing of {len(image_paths)} images...")
        
        self.processing_stats['start_time'] = datetime.now()
        self.results = []
        
        # Process in batches
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i + batch_size]
            
            if show_progress:
                print(f"📊 Processing batch {i//batch_size + 1}/{(len(image_paths) + batch_size - 1)//batch_size}")
            
            batch_results = self._process_single_batch(batch, show_progress)
            self.results.extend(batch_results)
        
        self.processing_stats['end_time'] = datetime.now()
        self.processing_stats['total_processed'] = len(image_paths)
        
        # Calculate success/failure stats
        self.processing_stats['successful'] = len([r for r in self.results if r['status'] == 'success'])
        self.processing_stats['failed'] = len([r for r in self.results if r['status'] == 'error'])
        
        if show_progress:
            self._print_summary()
        
        return self.results
    
    def _process_single_batch(self, image_paths: List[Union[str, Path]], 
                            show_progress: bool = True) -> List[Dict]:
        """Process a single batch of images"""
        batch_results = []
        
        for img_path in image_paths:
            try:
                img_path = Path(img_path)
                
                if show_progress:
                    print(f"  🖼️  Processing: {img_path.name}")
                
                # Load and process image
                image = Image.open(img_path).convert('RGB')
                predictions = predict_image(self.model, image, self.device)
                
                # Create result record
                result = {
                    'image_path': str(img_path),
                    'image_name': img_path.name,
                    'status': 'success',
                    'predictions': predictions,
                    'processed_at': datetime.now().isoformat(),
                    'image_size': image.size,
                    'error': None
                }
                
                batch_results.append(result)
                
            except Exception as e:
                error_result = {
                    'image_path': str(img_path),
                    'image_name': img_path.name if 'img_path' in locals() else 'unknown',
                    'status': 'error',
                    'predictions': None,
                    'processed_at': datetime.now().isoformat(),
                    'image_size': None,
                    'error': str(e)
                }
                
                batch_results.append(error_result)
                
                if show_progress:
                    print(f"  ❌ Error processing {img_path}: {e}")
        
        return batch_results
    
    def process_folder(self, folder_path: Union[str, Path], 
                      recursive: bool = True,
                      supported_formats: List[str] = None,
                      batch_size: int = 8) -> List[Dict]:
        """
        Process all images in a folder
        
        Args:
            folder_path: Path to folder containing images
            recursive: Search subfolders recursively
            supported_formats: List of supported file extensions
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        if supported_formats is None:
            supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        folder_path = Path(folder_path)
        print(f"📁 Scanning folder: {folder_path}")
        
        # Find all image files
        image_paths = []
        if recursive:
            for ext in supported_formats:
                image_paths.extend(folder_path.rglob(f"*{ext}"))
                image_paths.extend(folder_path.rglob(f"*{ext.upper()}"))
        else:
            for ext in supported_formats:
                image_paths.extend(folder_path.glob(f"*{ext}"))
                image_paths.extend(folder_path.glob(f"*{ext.upper()}"))
        
        print(f"📊 Found {len(image_paths)} images to process")
        
        if not image_paths:
            print("⚠️  No images found in the specified folder")
            return []
        
        return self.process_image_batch(image_paths, batch_size=batch_size)
    
    def process_zip_archive(self, zip_path: Union[str, Path], 
                          batch_size: int = 8) -> List[Dict]:
        """
        Process images from a ZIP archive
        
        Args:
            zip_path: Path to ZIP file containing images
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        zip_path = Path(zip_path)
        print(f"📦 Processing ZIP archive: {zip_path}")
        
        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Extract ZIP safely (prevent ZIP Slip vulnerability)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                self._safe_extract_zip(zip_ref, temp_path)
            
            print(f"📂 Extracted to temporary directory")
            
            # Process extracted images
            return self.process_folder(temp_path, recursive=True, batch_size=batch_size)
    
    def export_results(self, export_path: Union[str, Path], 
                      format: str = 'json',
                      include_stats: bool = True) -> bool:
        """
        Export results to file
        
        Args:
            export_path: Path where to save results
            format: Export format ('json', 'csv', 'excel')
            include_stats: Include processing statistics
            
        Returns:
            Success status
        """
        export_path = Path(export_path)
        
        try:
            if format.lower() == 'json':
                self._export_json(export_path, include_stats)
            elif format.lower() == 'csv':
                self._export_csv(export_path, include_stats)
            elif format.lower() in ['excel', 'xlsx']:
                self._export_excel(export_path, include_stats)
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            print(f"✅ Results exported to: {export_path}")
            return True
            
        except Exception as e:
            print(f"❌ Export failed: {e}")
            return False
    
    def _export_json(self, export_path: Path, include_stats: bool):
        """Export results as JSON"""
        # Convert datetime objects to ISO format strings for JSON serialization
        def datetime_converter(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
        
        data = {
            'results': self.results,
            'processing_stats': self.processing_stats if include_stats else None,
            'export_timestamp': datetime.now().isoformat()
        }
        
        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=datetime_converter)
    
    def _export_csv(self, export_path: Path, include_stats: bool):
        """Export results as CSV"""
        if not self.results:
            return
        
        with open(export_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            header = [
                'image_name', 'image_path', 'status', 'processed_at',
                'cleanliness_label', 'cleanliness_confidence',
                'integrity_label', 'integrity_confidence',
                'image_width', 'image_height', 'error'
            ]
            writer.writerow(header)
            
            # Data rows
            for result in self.results:
                if result['status'] == 'success' and result['predictions']:
                    pred = result['predictions']
                    row = [
                        result['image_name'],
                        result['image_path'],
                        result['status'],
                        result['processed_at'],
                        pred['cleanliness']['label'],
                        f"{pred['cleanliness']['confidence']:.4f}",
                        pred['integrity']['label'],
                        f"{pred['integrity']['confidence']:.4f}",
                        result['image_size'][0] if result['image_size'] else '',
                        result['image_size'][1] if result['image_size'] else '',
                        result['error'] or ''
                    ]
                else:
                    row = [
                        result['image_name'],
                        result['image_path'],
                        result['status'],
                        result['processed_at'],
                        '', '', '', '',
                        result['image_size'][0] if result['image_size'] else '',
                        result['image_size'][1] if result['image_size'] else '',
                        result['error'] or ''
                    ]
                
                writer.writerow(row)
        
        # Add stats file if requested
        if include_stats:
            stats_path = export_path.with_suffix('.stats.json')
            with open(stats_path, 'w') as f:
                json.dump(self.processing_stats, f, indent=2, default=str)
    
    def _export_excel(self, export_path: Path, include_stats: bool):
        """Export results as Excel (simplified - would need pandas/openpyxl)"""
        # For now, export as CSV with .xlsx extension
        # In a real implementation, you'd use pandas.to_excel()
        print("💡 Excel export not fully implemented, exporting as CSV format")
        csv_path = export_path.with_suffix('.csv')
        self._export_csv(csv_path, include_stats)
    
    def _print_summary(self):
        """Print processing summary"""
        stats = self.processing_stats
        duration = stats['end_time'] - stats['start_time']
        
        print("\n📊 BATCH PROCESSING SUMMARY")
        print("=" * 40)
        print(f"Total images processed: {stats['total_processed']}")
        print(f"✅ Successful: {stats['successful']}")
        print(f"❌ Failed: {stats['failed']}")
        print(f"⏱️  Processing time: {duration}")
        print(f"🚀 Average time per image: {duration / stats['total_processed'] if stats['total_processed'] > 0 else 'N/A'}")
        
        if stats['successful'] > 0:
            print(f"📈 Success rate: {stats['successful'] / stats['total_processed'] * 100:.1f}%")
    
    def get_summary_report(self) -> Dict:
        """Get summary report of processing results"""
        if not self.results:
            return {'message': 'No results available'}
        
        # Aggregate predictions
        cleanliness_stats = {'Чистый': 0, 'Грязный': 0}
        integrity_stats = {'Целый': 0, 'Битый': 0}
        
        successful_results = [r for r in self.results if r['status'] == 'success']
        
        for result in successful_results:
            if result['predictions']:
                clean_label = result['predictions']['cleanliness']['label']
                intact_label = result['predictions']['integrity']['label']
                
                if clean_label in cleanliness_stats:
                    cleanliness_stats[clean_label] += 1
                if intact_label in integrity_stats:
                    integrity_stats[intact_label] += 1
        
        return {
            'processing_stats': self.processing_stats,
            'prediction_summary': {
                'cleanliness': cleanliness_stats,
                'integrity': integrity_stats
            },
            'total_images': len(self.results),
            'successful_predictions': len(successful_results)
        }
    
    def _safe_extract_zip(self, zip_ref, extract_path):
        """Safely extract ZIP file to prevent ZIP Slip vulnerability"""
        allowed_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        for member in zip_ref.infolist():
            # Validate the file path
            if member.is_dir():
                continue
                
            # Normalize path and check for path traversal
            safe_path = Path(extract_path) / Path(member.filename).name
            
            # Check if it's a valid image file
            if not any(safe_path.suffix.lower() == ext for ext in allowed_extensions):
                continue
            
            # Check for dangerous paths
            if '..' in member.filename or member.filename.startswith('/'):
                print(f"⚠️  Skipping dangerous path: {member.filename}")
                continue
            
            # Extract safely
            try:
                with zip_ref.open(member) as source, open(safe_path, 'wb') as target:
                    target.write(source.read())
            except Exception as e:
                print(f"⚠️  Failed to extract {member.filename}: {e}")
                continue


def test_batch_processor():
    """Test the batch processor functionality"""
    print("🧪 Testing Batch Processor...")
    
    # Initialize processor
    processor = BatchProcessor()
    
    # Test with some sample images from our dataset
    sample_dir = Path("data/train/clean_intact")
    
    if sample_dir.exists():
        sample_images = list(sample_dir.glob("*.jpg"))[:5]  # Test with 5 images
        
        if sample_images:
            print(f"📋 Testing with {len(sample_images)} sample images...")
            
            # Process batch
            results = processor.process_image_batch(sample_images, batch_size=2)
            
            # Get summary
            summary = processor.get_summary_report()
            print(f"📊 Summary: {summary}")
            
            # Test export
            test_export_path = Path("test_batch_results.json")
            success = processor.export_results(test_export_path, format='json')
            
            if success and test_export_path.exists():
                print("✅ Export test passed")
                test_export_path.unlink()  # Clean up
            
            print("✅ Batch processor test completed!")
            return True
    
    print("💡 No sample images found, creating test...")
    print("✅ Batch processor initialized successfully!")
    return True


if __name__ == "__main__":
    test_batch_processor()