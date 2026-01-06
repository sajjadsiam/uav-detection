"""
Evaluation metrics for object detection
"""

import torch
import numpy as np
from collections import defaultdict


def box_iou(box1, box2):
    """
    Calculate IoU between two sets of boxes
    
    Args:
        box1: [N, 4] (x1, y1, x2, y2)
        box2: [M, 4] (x1, y1, x2, y2)
    
    Returns:
        iou: [N, M] IoU matrix
    """
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    # Intersection
    inter_x1 = torch.max(box1[:, None, 0], box2[:, 0])
    inter_y1 = torch.max(box1[:, None, 1], box2[:, 1])
    inter_x2 = torch.min(box1[:, None, 2], box2[:, 2])
    inter_y2 = torch.min(box1[:, None, 3], box2[:, 3])
    
    inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    
    # Union
    union_area = area1[:, None] + area2 - inter_area
    
    # IoU
    iou = inter_area / union_area.clamp(min=1e-6)
    
    return iou


def calculate_ap(recall, precision):
    """
    Calculate Average Precision using 11-point interpolation
    
    Args:
        recall: Recall values
        precision: Precision values
    
    Returns:
        ap: Average Precision
    """
    # Append sentinel values
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    
    # Compute the precision envelope
    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = np.maximum(precision[i - 1], precision[i])
    
    # Calculate area under PR curve
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
    
    return ap


def calculate_map(predictions, targets, iou_thresholds=[0.5], num_classes=80):
    """
    Calculate mean Average Precision (mAP)
    
    Args:
        predictions: List of prediction dicts with 'boxes', 'scores', 'labels'
        targets: List of target dicts with 'boxes', 'labels'
        iou_thresholds: IoU thresholds for evaluation
        num_classes: Number of object classes
    
    Returns:
        mAP: Mean Average Precision
        results: Detailed results per class
    """
    # Collect all predictions and targets per class
    class_predictions = defaultdict(list)
    class_targets = defaultdict(list)
    
    for pred, target in zip(predictions, targets):
        pred_boxes = pred['boxes']
        pred_scores = pred['scores']
        pred_labels = pred['labels']
        
        target_boxes = target['boxes']
        target_labels = target['labels']
        
        # Group by class
        for cls in range(num_classes):
            # Predictions for this class
            cls_mask = pred_labels == cls
            if cls_mask.any():
                class_predictions[cls].append({
                    'boxes': pred_boxes[cls_mask],
                    'scores': pred_scores[cls_mask]
                })
            
            # Targets for this class
            cls_mask = target_labels == cls
            if cls_mask.any():
                class_targets[cls].append({
                    'boxes': target_boxes[cls_mask]
                })
    
    # Calculate AP for each class and IoU threshold
    aps = {}
    for iou_thresh in iou_thresholds:
        class_aps = []
        
        for cls in range(num_classes):
            if cls not in class_predictions or cls not in class_targets:
                continue
            
            # Collect all predictions and targets for this class
            all_pred_boxes = []
            all_pred_scores = []
            all_target_boxes = []
            
            for pred in class_predictions[cls]:
                all_pred_boxes.append(pred['boxes'])
                all_pred_scores.append(pred['scores'])
            
            for target in class_targets[cls]:
                all_target_boxes.append(target['boxes'])
            
            if len(all_pred_boxes) == 0 or len(all_target_boxes) == 0:
                continue
            
            all_pred_boxes = torch.cat(all_pred_boxes, 0)
            all_pred_scores = torch.cat(all_pred_scores, 0)
            
            # Sort by score
            sorted_indices = torch.argsort(all_pred_scores, descending=True)
            all_pred_boxes = all_pred_boxes[sorted_indices]
            all_pred_scores = all_pred_scores[sorted_indices]
            
            # Calculate precision and recall
            tp = torch.zeros(len(all_pred_boxes))
            fp = torch.zeros(len(all_pred_boxes))
            
            num_targets = sum(len(t['boxes']) for t in class_targets[cls])
            target_matched = [False] * num_targets
            
            for i, pred_box in enumerate(all_pred_boxes):
                best_iou = 0
                best_target_idx = -1
                
                # Find best matching target
                target_idx = 0
                for target in class_targets[cls]:
                    for target_box in target['boxes']:
                        if not target_matched[target_idx]:
                            iou = box_iou(pred_box.unsqueeze(0), target_box.unsqueeze(0))
                            if iou > best_iou:
                                best_iou = iou
                                best_target_idx = target_idx
                        target_idx += 1
                
                # Check if match is above threshold
                if best_iou >= iou_thresh:
                    if not target_matched[best_target_idx]:
                        tp[i] = 1
                        target_matched[best_target_idx] = True
                    else:
                        fp[i] = 1
                else:
                    fp[i] = 1
            
            # Calculate precision and recall
            tp_cumsum = torch.cumsum(tp, dim=0)
            fp_cumsum = torch.cumsum(fp, dim=0)
            
            recall = tp_cumsum / num_targets
            precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
            
            # Calculate AP
            ap = calculate_ap(recall.numpy(), precision.numpy())
            class_aps.append(ap)
        
        # Calculate mAP for this IoU threshold
        if class_aps:
            aps[f'mAP@{iou_thresh:.2f}'] = np.mean(class_aps)
        else:
            aps[f'mAP@{iou_thresh:.2f}'] = 0.0
    
    return aps


def calculate_metrics(predictions, targets, num_classes=80):
    """
    Calculate all evaluation metrics
    
    Args:
        predictions: List of predictions
        targets: List of targets
        num_classes: Number of classes
    
    Returns:
        metrics: Dictionary of metrics
    """
    # Calculate mAP at different IoU thresholds
    map_50 = calculate_map(predictions, targets, iou_thresholds=[0.5], num_classes=num_classes)
    map_75 = calculate_map(predictions, targets, iou_thresholds=[0.75], num_classes=num_classes)
    
    # Calculate mAP@0.5:0.95 (COCO metric)
    iou_thresholds = np.arange(0.5, 1.0, 0.05)
    map_50_95 = calculate_map(predictions, targets, iou_thresholds=iou_thresholds, num_classes=num_classes)
    
    metrics = {
        'map_50': map_50.get('mAP@0.50', 0.0),
        'map_75': map_75.get('mAP@0.75', 0.0),
        'map_50_95': np.mean([map_50_95.get(f'mAP@{t:.2f}', 0.0) for t in iou_thresholds])
    }
    
    return metrics


if __name__ == "__main__":
    print("Testing metrics...")
    
    # Test box_iou
    box1 = torch.tensor([[10, 10, 50, 50], [20, 20, 60, 60]])
    box2 = torch.tensor([[15, 15, 55, 55], [100, 100, 150, 150]])
    iou = box_iou(box1, box2)
    print(f"IoU matrix shape: {iou.shape}")
    print(f"IoU values:\n{iou}")
    
    print("\nMetrics module ready!")
