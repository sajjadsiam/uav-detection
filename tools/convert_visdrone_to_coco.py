"""
Tool to convert VisDrone annotations to COCO format
"""

import json
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Convert VisDrone to COCO format')
    parser.add_argument('--input', type=str, required=True, help='Path to VisDrone dataset folder')
    parser.add_argument('--output', type=str, required=True, help='Output COCO JSON file')
    return parser.parse_args()


def visdrone_to_coco(visdrone_root, output_json):
    """
    Convert VisDrone dataset to COCO format
    
    VisDrone annotation format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    
    Categories:
    0: ignored regions
    1: pedestrian
    2: people
    3: bicycle
    4: car
    5: van
    6: truck
    7: tricycle
    8: awning-tricycle
    9: bus
    10: motor
    11: others
    """
    
    visdrone_root = Path(visdrone_root)
    img_dir = visdrone_root / 'images'
    ann_dir = visdrone_root / 'annotations'
    
    # COCO format structure
    coco_data = {
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # Define categories (skip 0 as it's ignored regions)
    categories = [
        {'id': 1, 'name': 'pedestrian'},
        {'id': 2, 'name': 'people'},
        {'id': 3, 'name': 'bicycle'},
        {'id': 4, 'name': 'car'},
        {'id': 5, 'name': 'van'},
        {'id': 6, 'name': 'truck'},
        {'id': 7, 'name': 'tricycle'},
        {'id': 8, 'name': 'awning-tricycle'},
        {'id': 9, 'name': 'bus'},
        {'id': 10, 'name': 'motor'}
    ]
    
    coco_data['categories'] = categories
    
    # Get all annotation files
    ann_files = sorted(list(ann_dir.glob('*.txt')))
    
    annotation_id = 1
    
    print(f'Converting {len(ann_files)} images...')
    
    for img_id, ann_file in enumerate(tqdm(ann_files), start=1):
        # Get corresponding image file
        img_name = ann_file.stem + '.jpg'
        img_path = img_dir / img_name
        
        if not img_path.exists():
            print(f'Warning: Image not found: {img_path}')
            continue
        
        # Get image dimensions
        img = Image.open(img_path)
        width, height = img.size
        
        # Add image info
        coco_data['images'].append({
            'id': img_id,
            'file_name': img_name,
            'width': width,
            'height': height
        })
        
        # Parse annotations
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                
                if len(parts) < 8:
                    continue
                
                bbox_left = int(parts[0])
                bbox_top = int(parts[1])
                bbox_width = int(parts[2])
                bbox_height = int(parts[3])
                score = int(parts[4])
                category = int(parts[5])
                truncation = int(parts[6])
                occlusion = int(parts[7])
                
                # Skip ignored regions and invalid categories
                if category == 0 or category > 10:
                    continue
                
                # Skip invalid boxes
                if bbox_width <= 0 or bbox_height <= 0:
                    continue
                
                # Add annotation
                coco_data['annotations'].append({
                    'id': annotation_id,
                    'image_id': img_id,
                    'category_id': category,
                    'bbox': [bbox_left, bbox_top, bbox_width, bbox_height],
                    'area': bbox_width * bbox_height,
                    'iscrowd': 0,
                    'truncation': truncation,
                    'occlusion': occlusion,
                    'score': score
                })
                
                annotation_id += 1
    
    # Save COCO JSON
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f'\nConversion complete!')
    print(f'Images: {len(coco_data["images"])}')
    print(f'Annotations: {len(coco_data["annotations"])}')
    print(f'Categories: {len(coco_data["categories"])}')
    print(f'Output saved to: {output_path}')


if __name__ == '__main__':
    args = parse_args()
    visdrone_to_coco(args.input, args.output)
