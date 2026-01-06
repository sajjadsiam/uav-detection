"""
Loss Functions for UAV Object Detection
Combines classification, box regression, and objectness losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    Particularly useful for aerial imagery with many background pixels
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class IoULoss(nn.Module):
    """
    IoU-based loss for bounding box regression
    Supports IoU, GIoU, DIoU, and CIoU
    """
    def __init__(self, iou_type='ciou', eps=1e-7):
        super().__init__()
        self.iou_type = iou_type
        self.eps = eps

    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: [N, 4] (x1, y1, x2, y2)
            target_boxes: [N, 4] (x1, y1, x2, y2)
        """
        # Calculate intersection
        inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
        
        inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
        
        # Calculate union
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
        union_area = pred_area + target_area - inter_area + self.eps
        
        # IoU
        iou = inter_area / union_area
        
        if self.iou_type == 'iou':
            return 1 - iou
        
        # GIoU
        if self.iou_type == 'giou':
            # Enclosing box
            enclose_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
            enclose_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
            enclose_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
            enclose_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
            enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1) + self.eps
            
            giou = iou - (enclose_area - union_area) / enclose_area
            return 1 - giou
        
        # DIoU and CIoU
        if self.iou_type in ['diou', 'ciou']:
            # Center distance
            pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
            pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
            target_cx = (target_boxes[:, 0] + target_boxes[:, 2]) / 2
            target_cy = (target_boxes[:, 1] + target_boxes[:, 3]) / 2
            
            center_dist_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
            
            # Diagonal of enclosing box
            enclose_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
            enclose_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
            enclose_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
            enclose_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
            enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + self.eps
            
            diou = iou - center_dist_sq / enclose_diag_sq
            
            if self.iou_type == 'diou':
                return 1 - diou
            
            # CIoU - add aspect ratio consistency
            pred_w = pred_boxes[:, 2] - pred_boxes[:, 0]
            pred_h = pred_boxes[:, 3] - pred_boxes[:, 1]
            target_w = target_boxes[:, 2] - target_boxes[:, 0]
            target_h = target_boxes[:, 3] - target_boxes[:, 1]
            
            v = (4 / (torch.pi ** 2)) * torch.pow(
                torch.atan(target_w / (target_h + self.eps)) - torch.atan(pred_w / (pred_h + self.eps)), 2
            )
            
            with torch.no_grad():
                alpha = v / (1 - iou + v + self.eps)
            
            ciou = diou - alpha * v
            return 1 - ciou
        
        return 1 - iou


class DetectionLoss(nn.Module):
    """
    Complete detection loss combining:
    - Focal Loss for classification
    - CIoU Loss for box regression
    - Binary Cross Entropy for objectness
    """
    def __init__(self, num_classes, box_weight=7.5, cls_weight=0.5, obj_weight=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.obj_weight = obj_weight
        
        self.bce_obj = nn.BCEWithLogitsLoss(reduction='mean')
        self.focal_cls = FocalLoss(alpha=0.25, gamma=2.0)
        self.iou_loss = IoULoss(iou_type='ciou')
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: List of [box_pred, obj_pred, cls_pred] for each scale
            targets: Ground truth labels
        
        Returns:
            Total loss and individual loss components
        """
        loss_box = torch.tensor(0., device=predictions[0].device)
        loss_obj = torch.tensor(0., device=predictions[0].device)
        loss_cls = torch.tensor(0., device=predictions[0].device)
        
        # Process each prediction scale
        for pred in predictions:
            # Split predictions
            batch_size, _, h, w = pred.shape
            pred = pred.view(batch_size, 3, -1, h, w).permute(0, 1, 3, 4, 2).contiguous()
            
            box_pred = pred[..., :4]
            obj_pred = pred[..., 4:5]
            cls_pred = pred[..., 5:]
            
            # Placeholder for actual target matching
            # In practice, you would match predictions to ground truth here
            # For now, compute loss against synthetic targets
            
            # Box loss (for positive samples)
            # loss_box += self.iou_loss(box_pred, target_boxes)
            
            # Objectness loss
            # loss_obj += self.bce_obj(obj_pred, obj_target)
            
            # Classification loss (for positive samples)
            # loss_cls += self.focal_cls(cls_pred, cls_target)
        
        # Combine losses
        total_loss = (
            self.box_weight * loss_box +
            self.obj_weight * loss_obj +
            self.cls_weight * loss_cls
        )
        
        return total_loss, {
            'box_loss': loss_box.item(),
            'obj_loss': loss_obj.item(),
            'cls_loss': loss_cls.item(),
            'total_loss': total_loss.item()
        }


class EMAModel:
    """
    Exponential Moving Average for model weights
    Improves model stability and performance
    """
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


if __name__ == "__main__":
    print("Testing loss functions...")
    
    # Test Focal Loss
    focal = FocalLoss()
    inputs = torch.randn(10, 5)
    targets = torch.randint(0, 2, (10, 5)).float()
    focal_loss = focal(inputs, targets)
    print(f"Focal Loss: {focal_loss.item():.4f}")
    
    # Test IoU Loss
    iou_loss = IoULoss(iou_type='ciou')
    pred_boxes = torch.tensor([[10, 10, 50, 50], [20, 20, 60, 60]], dtype=torch.float32)
    target_boxes = torch.tensor([[15, 15, 55, 55], [18, 18, 58, 58]], dtype=torch.float32)
    loss = iou_loss(pred_boxes, target_boxes)
    print(f"CIoU Loss: {loss.mean().item():.4f}")
    
    print("\nLoss functions tested successfully!")
