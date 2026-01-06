"""
Inference script for UAV Object Detection
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import argparse
from PIL import Image
import time

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.detector import create_uav_detector
from utils.general import load_checkpoint
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description='Inference for UAV Object Detection')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights')
    parser.add_argument('--source', type=str, required=True, help='Source: image, video, or directory')
    parser.add_argument('--data', type=str, default='configs/data_config.yaml', help='Data config')
    parser.add_argument('--img-size', type=int, default=640, help='Inference image size')
    parser.add_argument('--conf-thresh', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou-thresh', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--save-dir', type=str, default='runs/detect', help='Save directory')
    parser.add_argument('--name', type=str, default='exp', help='Experiment name')
    parser.add_argument('--save-txt', action='store_true', help='Save results to txt')
    parser.add_argument('--save-conf', action='store_true', help='Save confidences')
    parser.add_argument('--view-img', action='store_true', help='Display results')
    parser.add_argument('--model-size', type=str, default='m', help='Model size')
    
    return parser.parse_args()


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize and pad image while maintaining aspect ratio"""
    shape = img.shape[:2]  # current shape [height, width]
    
    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    
    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    
    dw /= 2  # divide padding into 2 sides
    dh /= 2
    
    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    return img, r, (dw, dh)


def preprocess(img, img_size=640):
    """Preprocess image for inference"""
    img, ratio, pad = letterbox(img, new_shape=(img_size, img_size))
    
    # Convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Normalize
    img = img.astype(np.float32) / 255.0
    
    # Transpose and add batch dimension
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, 0)
    
    return torch.from_numpy(img), ratio, pad


def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, max_det=300):
    """
    Non-Maximum Suppression (NMS)
    
    Args:
        prediction: [batch, num_boxes, 85] (x, y, w, h, obj_conf, cls_conf...)
        conf_thres: Confidence threshold
        iou_thres: IoU threshold
        max_det: Maximum detections
    
    Returns:
        List of detections per image [n, 6] (x1, y1, x2, y2, conf, cls)
    """
    output = []
    
    for pred in prediction:
        # Filter by confidence
        pred = pred[pred[:, 4] > conf_thres]
        
        if not pred.shape[0]:
            output.append(torch.zeros((0, 6)))
            continue
        
        # Compute class confidence
        pred[:, 5:] *= pred[:, 4:5]  # conf = obj_conf * cls_conf
        
        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = pred[:, :4].clone()
        box[:, 0] = pred[:, 0] - pred[:, 2] / 2  # x1
        box[:, 1] = pred[:, 1] - pred[:, 3] / 2  # y1
        box[:, 2] = pred[:, 0] + pred[:, 2] / 2  # x2
        box[:, 3] = pred[:, 1] + pred[:, 3] / 2  # y2
        
        # Get class with highest confidence
        conf, cls = pred[:, 5:].max(1, keepdim=True)
        
        # Concatenate box, conf, cls
        det = torch.cat((box, conf, cls.float()), 1)
        
        # Filter by confidence again
        det = det[conf.view(-1) > conf_thres]
        
        # NMS per class
        keep = torchvision.ops.nms(det[:, :4], det[:, 4], iou_thres)
        
        if keep.shape[0] > max_det:
            keep = keep[:max_det]
        
        output.append(det[keep])
    
    return output


def draw_boxes(img, boxes, class_names, colors=None):
    """Draw bounding boxes on image"""
    if colors is None:
        colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in range(len(class_names))]
    
    for box in boxes:
        x1, y1, x2, y2, conf, cls = box
        x1, y1, x2, y2, cls = int(x1), int(y1), int(x2), int(y2), int(cls)
        
        color = colors[cls]
        label = f'{class_names[cls]} {conf:.2f}'
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
        
        # Draw label text
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    return img


def detect_image(model, img_path, args, class_names, device):
    """Detect objects in single image"""
    # Read image
    img0 = cv2.imread(str(img_path))
    
    # Preprocess
    img, ratio, pad = preprocess(img0, args.img_size)
    img = img.to(device)
    
    # Inference
    with torch.no_grad():
        t1 = time.time()
        pred = model(img)
        t2 = time.time()
    
    # Post-process
    # Note: Actual NMS implementation would go here
    # For now, this is a placeholder
    
    print(f'Inference time: {(t2-t1)*1000:.2f}ms')
    
    # Draw results
    # result_img = draw_boxes(img0.copy(), detections, class_names)
    
    return img0


def main():
    args = parse_args()
    
    # Create save directory
    save_dir = Path(args.save_dir) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load data config
    with open(args.data, 'r') as f:
        data_config = yaml.safe_load(f)
    
    num_classes = data_config['nc']
    class_names = [data_config['names'][i] for i in range(num_classes)]
    
    # Create model
    print(f'Loading model from {args.weights}')
    model = create_uav_detector(num_classes=num_classes, model_size=args.model_size)
    load_checkpoint(model, args.weights)
    model = model.to(device)
    model.eval()
    
    # Check source type
    source = Path(args.source)
    
    if source.is_file():
        # Single image or video
        if source.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            print(f'Processing image: {source}')
            result = detect_image(model, source, args, class_names, device)
            
            # Save result
            save_path = save_dir / source.name
            cv2.imwrite(str(save_path), result)
            print(f'Saved to {save_path}')
        else:
            print('Video inference not yet implemented')
    
    elif source.is_dir():
        # Directory of images
        print(f'Processing directory: {source}')
        image_files = list(source.glob('*.jpg')) + list(source.glob('*.png'))
        
        for img_path in image_files:
            print(f'Processing {img_path.name}')
            result = detect_image(model, img_path, args, class_names, device)
            
            # Save result
            save_path = save_dir / img_path.name
            cv2.imwrite(str(save_path), result)
    
    else:
        print(f'Source not found: {source}')
    
    print(f'\nResults saved to {save_dir}')


if __name__ == '__main__':
    main()
