"""
Training Script for UAV Aerial Image Object Detection
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import argparse
from pathlib import Path

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.detector import create_uav_detector
from models.loss import DetectionLoss, EMAModel
from utils.dataset import UAVDataset, create_dataloader
from utils.metrics import calculate_map, calculate_metrics
from utils.general import set_seed, save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Train UAV Object Detection Model')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml', help='Path to config file')
    parser.add_argument('--data', type=str, required=True, help='Path to dataset config')
    parser.add_argument('--epochs', type=int, default=300, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--workers', type=int, default=8, help='Number of data loading workers')
    parser.add_argument('--model-size', type=str, default='m', choices=['n', 's', 'm', 'l', 'x'], 
                        help='Model size')
    parser.add_argument('--resume', type=str, default='', help='Resume from checkpoint')
    parser.add_argument('--pretrained', type=str, default='', help='Load pretrained weights')
    parser.add_argument('--save-dir', type=str, default='runs/train', help='Directory to save results')
    parser.add_argument('--name', type=str, default='exp', help='Experiment name')
    parser.add_argument('--cache', action='store_true', help='Cache images for faster training')
    parser.add_argument('--amp', action='store_true', help='Use automatic mixed precision')
    parser.add_argument('--freeze', type=int, default=0, help='Number of layers to freeze')
    parser.add_argument('--optimizer', type=str, default='AdamW', choices=['SGD', 'Adam', 'AdamW'])
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.0005, help='Weight decay')
    parser.add_argument('--momentum', type=float, default=0.937, help='SGD momentum')
    parser.add_argument('--warmup-epochs', type=int, default=3, help='Warmup epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, scaler=None, ema=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    loss_items = {'box_loss': 0, 'obj_loss': 0, 'cls_loss': 0}
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass with AMP
        if scaler is not None:
            with torch.cuda.amp.autocast():
                predictions = model(images)
                loss, loss_dict = criterion(predictions, targets)
        else:
            predictions = model(images)
            loss, loss_dict = criterion(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Update EMA
        if ema is not None:
            ema.update()
        
        # Update metrics
        total_loss += loss.item()
        for k, v in loss_dict.items():
            if k in loss_items:
                loss_items[k] += v
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'box': f'{loss_dict["box_loss"]:.4f}',
            'obj': f'{loss_dict["obj_loss"]:.4f}',
            'cls': f'{loss_dict["cls_loss"]:.4f}'
        })
    
    # Calculate average losses
    n_batches = len(dataloader)
    avg_loss = total_loss / n_batches
    avg_loss_items = {k: v / n_batches for k, v in loss_items.items()}
    
    return avg_loss, avg_loss_items


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc=f'Validation {epoch}')
    
    for images, targets in pbar:
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        predictions = model(images)
        loss, loss_dict = criterion(predictions, targets)
        
        total_loss += loss.item()
        
        # Collect predictions and targets for metrics
        all_predictions.extend(predictions)
        all_targets.extend(targets)
        
        pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    metrics = calculate_metrics(all_predictions, all_targets)
    map_50 = metrics.get('map_50', 0.0)
    map_50_95 = metrics.get('map_50_95', 0.0)
    
    return avg_loss, map_50, map_50_95, metrics


def create_optimizer(model, args):
    """Create optimizer"""
    # Separate parameters for different learning rates
    pg0, pg1, pg2 = [], [], []  # optimizer parameter groups
    
    for k, v in model.named_modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
            pg2.append(v.bias)  # biases
        if isinstance(v, nn.BatchNorm2d):
            pg0.append(v.weight)  # no decay
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
            pg1.append(v.weight)  # apply decay
    
    if args.optimizer == 'Adam':
        optimizer = optim.Adam(pg0, lr=args.lr, betas=(args.momentum, 0.999))
    elif args.optimizer == 'AdamW':
        optimizer = optim.AdamW(pg0, lr=args.lr, betas=(args.momentum, 0.999), weight_decay=0.0)
    else:  # SGD
        optimizer = optim.SGD(pg0, lr=args.lr, momentum=args.momentum, nesterov=True)
    
    optimizer.add_param_group({'params': pg1, 'weight_decay': args.weight_decay})  # add pg1 with weight_decay
    optimizer.add_param_group({'params': pg2})  # add pg2 (biases)
    
    return optimizer


def create_scheduler(optimizer, args, steps_per_epoch):
    """Create learning rate scheduler"""
    warmup_steps = args.warmup_epochs * steps_per_epoch
    total_steps = args.epochs * steps_per_epoch
    
    def lr_lambda(step):
        if step < warmup_steps:
            # Warmup
            return step / warmup_steps
        else:
            # Cosine annealing
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create save directory
    save_dir = Path(args.save_dir) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = save_dir / 'weights'
    weights_dir.mkdir(exist_ok=True)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load data config
    with open(args.data, 'r') as f:
        data_config = yaml.safe_load(f)
    
    num_classes = data_config['nc']
    class_names = data_config['names']
    
    print(f'Dataset: {data_config["name"]}')
    print(f'Number of classes: {num_classes}')
    print(f'Classes: {class_names}')
    
    # Create model
    print(f'Creating model (size: {args.model_size})...')
    model = create_uav_detector(num_classes=num_classes, model_size=args.model_size)
    model = model.to(device)
    
    # Load pretrained weights if specified
    if args.pretrained:
        print(f'Loading pretrained weights from {args.pretrained}')
        load_checkpoint(model, args.pretrained)
    
    # Freeze layers if specified
    if args.freeze > 0:
        print(f'Freezing first {args.freeze} layers...')
        freeze_layer_count = 0
        for name, param in model.named_parameters():
            if freeze_layer_count < args.freeze:
                param.requires_grad = False
                freeze_layer_count += 1
    
    # Create dataloaders
    print('Creating dataloaders...')
    train_loader = create_dataloader(
        data_config['train'],
        img_size=args.img_size,
        batch_size=args.batch_size,
        augment=True,
        cache=args.cache,
        workers=args.workers
    )
    
    val_loader = create_dataloader(
        data_config['val'],
        img_size=args.img_size,
        batch_size=args.batch_size,
        augment=False,
        cache=args.cache,
        workers=args.workers
    )
    
    # Create loss function
    criterion = DetectionLoss(num_classes=num_classes)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, args)
    scheduler = create_scheduler(optimizer, args, len(train_loader))
    
    # Create EMA model
    ema = EMAModel(model, decay=0.9999)
    
    # AMP scaler
    scaler = torch.cuda.amp.GradScaler() if args.amp else None
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_map = 0.0
    if args.resume:
        print(f'Resuming from checkpoint: {args.resume}')
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_map = checkpoint.get('best_map', 0.0)
    
    # Training loop
    print(f'\nStarting training for {args.epochs} epochs...')
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_loss_items = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, scaler, ema
        )
        
        # Update learning rate
        scheduler.step()
        
        # Validate
        if (epoch + 1) % 1 == 0:  # Validate every epoch
            # Use EMA model for validation
            ema.apply_shadow()
            val_loss, map_50, map_50_95, metrics = validate(
                model, val_loader, criterion, device, epoch
            )
            ema.restore()
            
            print(f'\nEpoch {epoch}/{args.epochs}:')
            print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
            print(f'mAP@0.5: {map_50:.4f} | mAP@0.5:0.95: {map_50_95:.4f}')
            
            # Save checkpoint
            is_best = map_50_95 > best_map
            best_map = max(map_50_95, best_map)
            
            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'ema': ema.shadow,
                'optimizer': optimizer.state_dict(),
                'best_map': best_map,
                'metrics': metrics
            }
            
            # Save last checkpoint
            save_checkpoint(checkpoint, False, weights_dir / 'last.pt')
            
            # Save best checkpoint
            if is_best:
                save_checkpoint(checkpoint, True, weights_dir / 'best.pt')
                print(f'New best mAP: {best_map:.4f}')
        
        # Save periodic checkpoint
        if (epoch + 1) % 50 == 0:
            checkpoint_path = weights_dir / f'epoch_{epoch}.pt'
            save_checkpoint({
                'epoch': epoch,
                'model': model.state_dict(),
                'ema': ema.shadow,
                'optimizer': optimizer.state_dict(),
                'best_map': best_map
            }, False, checkpoint_path)
    
    print('\nTraining completed!')
    print(f'Best mAP@0.5:0.95: {best_map:.4f}')
    print(f'Results saved to: {save_dir}')


if __name__ == '__main__':
    main()
