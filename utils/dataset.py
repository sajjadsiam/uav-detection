"""
Dataset utilities for UAV aerial image object detection
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
from PIL import Image


class UAVDataset(Dataset):
    """
    Dataset class for UAV aerial images
    Supports COCO format, YOLO format, and custom formats
    """
    def __init__(self, img_dir, ann_file=None, img_size=640, augment=False, cache=False, format='coco'):
        """
        Args:
            img_dir: Directory containing images
            ann_file: Annotation file path (COCO JSON or YOLO txt folder)
            img_size: Target image size
            augment: Whether to apply augmentations
            cache: Whether to cache images in memory
            format: Annotation format ('coco', 'yolo', or 'voc')
        """
        self.img_dir = Path(img_dir)
        self.ann_file = ann_file
        self.img_size = img_size
        self.augment = augment
        self.cache = cache
        self.format = format
        
        # Load annotations
        self.images, self.annotations = self._load_annotations()
        
        # Cache images if requested
        self.cached_images = {}
        if cache:
            print(f'Caching {len(self.images)} images...')
            for idx in range(len(self.images)):
                img_path = self.images[idx]
                self.cached_images[idx] = cv2.imread(str(img_path))
        
        # Setup augmentations
        self.transform = self._get_transforms()
    
    def _load_annotations(self):
        """Load annotations based on format"""
        if self.format == 'coco':
            return self._load_coco_annotations()
        elif self.format == 'yolo':
            return self._load_yolo_annotations()
        else:
            raise ValueError(f"Unsupported format: {self.format}")
    
    def _load_coco_annotations(self):
        """Load COCO format annotations"""
        with open(self.ann_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create image id to filename mapping
        images = {}
        for img_info in coco_data['images']:
            img_id = img_info['id']
            img_path = self.img_dir / img_info['file_name']
            images[img_id] = {
                'path': img_path,
                'width': img_info['width'],
                'height': img_info['height']
            }
        
        # Group annotations by image
        annotations = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in annotations:
                annotations[img_id] = []
            
            # Convert COCO box format [x, y, w, h] to [x1, y1, x2, y2]
            x, y, w, h = ann['bbox']
            box = [x, y, x + w, y + h]
            
            annotations[img_id].append({
                'bbox': box,
                'category_id': ann['category_id'],
                'area': ann['area'],
                'iscrowd': ann.get('iscrowd', 0)
            })
        
        # Convert to lists
        image_list = []
        ann_list = []
        for img_id in sorted(images.keys()):
            image_list.append(images[img_id]['path'])
            ann_list.append(annotations.get(img_id, []))
        
        return image_list, ann_list
    
    def _load_yolo_annotations(self):
        """Load YOLO format annotations"""
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(self.img_dir.glob(f'*{ext}')))
        
        annotations = []
        valid_images = []
        
        # Load corresponding label files
        for img_path in sorted(image_files):
            # Find label file
            label_path = img_path.parent.parent / 'labels' / img_path.stem
            label_path = label_path.with_suffix('.txt')
            
            if not label_path.exists():
                continue
            
            # Read image to get dimensions
            img = Image.open(img_path)
            img_w, img_h = img.size
            
            # Parse YOLO format: class x_center y_center width height (normalized)
            boxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center, y_center, w, h = map(float, parts[1:5])
                        
                        # Convert to pixel coordinates [x1, y1, x2, y2]
                        x1 = (x_center - w / 2) * img_w
                        y1 = (y_center - h / 2) * img_h
                        x2 = (x_center + w / 2) * img_w
                        y2 = (y_center + h / 2) * img_h
                        
                        boxes.append({
                            'bbox': [x1, y1, x2, y2],
                            'category_id': class_id,
                            'area': w * h * img_w * img_h,
                            'iscrowd': 0
                        })
            
            if boxes:
                valid_images.append(img_path)
                annotations.append(boxes)
        
        return valid_images, annotations
    
    def _get_transforms(self):
        """Get augmentation transforms"""
        if self.augment:
            # Training augmentations
            transform = A.Compose([
                A.LongestMaxSize(max_size=self.img_size),
                A.PadIfNeeded(
                    min_height=self.img_size,
                    min_width=self.img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114)
                ),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.RandomRotate90(p=0.1),
                A.OneOf([
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                ], p=0.5),
                A.GaussNoise(p=0.1),
                A.Blur(blur_limit=3, p=0.1),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
        else:
            # Validation transforms
            transform = A.Compose([
                A.LongestMaxSize(max_size=self.img_size),
                A.PadIfNeeded(
                    min_height=self.img_size,
                    min_width=self.img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114)
                ),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
        
        return transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        """Get a sample"""
        # Load image
        if self.cache and idx in self.cached_images:
            img = self.cached_images[idx]
        else:
            img = cv2.imread(str(self.images[idx]))
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        anns = self.annotations[idx]
        boxes = [ann['bbox'] for ann in anns]
        labels = [ann['category_id'] for ann in anns]
        
        # Apply transforms
        if len(boxes) > 0:
            transformed = self.transform(image=img, bboxes=boxes, class_labels=labels)
            img = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']
        else:
            transformed = self.transform(image=img, bboxes=[[0, 0, 1, 1]], class_labels=[0])
            img = transformed['image']
            boxes = []
            labels = []
        
        # Convert to tensors
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx])
        }
        
        return img, target


def collate_fn(batch):
    """Custom collate function for batching"""
    images, targets = zip(*batch)
    images = torch.stack(images, 0)
    return images, targets


def create_dataloader(data_path, img_size=640, batch_size=16, augment=False, 
                     cache=False, workers=8, format='coco'):
    """
    Create dataloader for training or validation
    
    Args:
        data_path: Path to images directory or annotation file
        img_size: Target image size
        batch_size: Batch size
        augment: Whether to apply augmentations
        cache: Whether to cache images
        workers: Number of data loading workers
        format: Annotation format
    
    Returns:
        DataLoader object
    """
    # Parse data path
    if isinstance(data_path, dict):
        img_dir = data_path['images']
        ann_file = data_path.get('annotations', None)
        format = data_path.get('format', 'coco')
    else:
        img_dir = data_path
        ann_file = None
    
    # Create dataset
    dataset = UAVDataset(
        img_dir=img_dir,
        ann_file=ann_file,
        img_size=img_size,
        augment=augment,
        cache=cache,
        format=format
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,  # Shuffle for training
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=workers > 0
    )
    
    return dataloader


if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset loading...")
    
    # Example usage
    # dataset = UAVDataset(
    #     img_dir='path/to/images',
    #     ann_file='path/to/annotations.json',
    #     img_size=640,
    #     augment=True,
    #     format='coco'
    # )
    
    # dataloader = create_dataloader(
    #     data_path='path/to/data',
    #     img_size=640,
    #     batch_size=4,
    #     augment=True
    # )
    
    print("Dataset utilities ready!")
