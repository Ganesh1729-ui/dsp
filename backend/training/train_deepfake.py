"""
Training script for Deepfake Detection CNN.
Trains EfficientNet-B4 on FaceForensics++ + Celeb-DF v2 + DFDC datasets.
"""
import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support


class DeepfakeDataset(Dataset):
    """
    Dataset for deepfake detection.
    Expects directory structure:
        data/
            real/
                img1.jpg, img2.jpg, ...
            fake/
                img1.jpg, img2.jpg, ...
    """
    
    def __init__(self, root_dir: str, transform=None, augmentation=False):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.augmentation = augmentation
        
        self.samples = []
        self.labels = []
        
        # Load real samples (label = 0)
        real_dir = self.root_dir / "real"
        if real_dir.exists():
            for img_path in real_dir.glob("*.jpg"):
                self.samples.append(str(img_path))
                self.labels.append(0)
            for img_path in real_dir.glob("*.png"):
                self.samples.append(str(img_path))
                self.labels.append(0)
        
        # Load fake samples (label = 1)
        fake_dir = self.root_dir / "fake"
        if fake_dir.exists():
            for img_path in fake_dir.glob("*.jpg"):
                self.samples.append(str(img_path))
                self.labels.append(1)
            for img_path in fake_dir.glob("*.png"):
                self.samples.append(str(img_path))
                self.labels.append(1)
        
        print(f"Loaded {len(self.samples)} samples ({sum(1 for l in self.labels if l == 0)} real, {sum(1 for l in self.labels if l == 1)} fake)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.float32)


class AugmentedDeepfakeDataset(Dataset):
    """
    Dataset with additional augmentations to simulate compression artifacts.
    """
    
    def __init__(self, root_dir: str, transform=None, quality_range=(40, 100)):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.quality_range = quality_range
        
        self.samples = []
        self.labels = []
        
        # Load all samples
        for split in ["real", "fake"]:
            split_dir = self.root_dir / split
            if split_dir.exists():
                for img_path in split_dir.glob("*.jpg"):
                    self.samples.append(str(img_path))
                    self.labels.append(1 if split == "fake" else 0)
                for img_path in split_dir.glob("*.png"):
                    self.samples.append(str(img_path))
                    self.labels.append(1 if split == "fake" else 0)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert("RGB")
        
        # Apply random JPEG compression to simulate transmission artifacts
        if np.random.random() > 0.5:
            quality = np.random.randint(*self.quality_range)
            from io import BytesIO
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            image = Image.open(buffer)
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.float32)


def get_model(pretrained: bool = True):
    """Get EfficientNet-B4 model for deepfake detection."""
    try:
        from efficientnet_pytorch import EfficientNet
        model = EfficientNet.from_pretrained('efficientnet-b4' if pretrained else 'efficientnet-b4')
        num_features = model._fc.in_features
        model._fc = nn.Linear(num_features, 1)
    except ImportError:
        print("efficientnet_pytorch not installed, using torchvision ResNet50 as fallback")
        from torchvision import models
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 1)
    
    return model


class WeightedBCELoss(nn.Module):
    """Weighted BCE loss to handle class imbalance (real:fake = 1:3)."""
    
    def __init__(self, pos_weight=3.0):
        super().__init__()
        self.pos_weight = pos_weight
    
    def forward(self, inputs, targets):
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight))(inputs, targets)
        return bce


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.sigmoid(outputs).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    # Calculate AUC
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.5
    
    return total_loss / len(dataloader), auc


def validate(model, dataloader, criterion, device):
    """Validate model and compute metrics."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.sigmoid(outputs).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    try:
        auc = roc_auc_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, 
            (np.array(all_preds) > 0.5).astype(int),
            average='binary'
        )
    except:
        auc, precision, recall, f1 = 0.5, 0.5, 0.5, 0.5
    
    return total_loss / len(dataloader), auc, precision, recall, f1


def main(args):
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = AugmentedDeepfakeDataset(args.train_dir, transform=train_transform)
    val_dataset = DeepfakeDataset(args.val_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Initialize model
    model = get_model(pretrained=True)
    model = model.to(device)
    
    # Loss and optimizer - weight positive class (fake) higher due to imbalance
    criterion = WeightedBCELoss(pos_weight=3.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss, train_auc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_auc, val_precision, val_recall, val_f1 = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        print(f"Val Precision: {val_precision:.4f}, Recall: {val_recall:.4f}, F1: {val_f1:.4f}")
        
        scheduler.step()
        
        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), args.output_dir / "best_deepfake.pth")
            print(f"Saved best model with val_auc={val_auc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= args.patience:
            print("Early stopping triggered")
            break
    
    # Export to ONNX
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    onnx_path = args.output_dir / "deepfake.onnx"
    torch.onnx.export(
        model,
        dummy_input.cpu(),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=11
    )
    print(f"Exported model to {onnx_path}")
    
    print(f"\nTraining complete! Best validation AUC: {best_val_auc:.4f}")
    print("\nBenchmark table (on validation set):")
    print(f"{'Metric':<15} {'Value':<10}")
    print(f"{'-'*25}")
    print(f"{'AUC-ROC':<15} {best_val_auc:<10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deepfake Detection Model")
    parser.add_argument("--train_dir", type=str, required=True, help="Training data directory")
    parser.add_argument("--val_dir", type=str, required=True, help="Validation data directory")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/deepfake"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (reduce for GPU)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    main(args)
