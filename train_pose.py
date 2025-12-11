import argparse
import os
from pathlib import Path
from typing import List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report
import cv2
from utils import load_dataset
from models.pose_model import PoseFeatureExtractor, create_pose_model


class PoseDataset(Dataset):

    def __init__(self, image_paths: List[str], labels: List[int], feature_extractor: PoseFeatureExtractor):
        self.image_paths = image_paths
        self.labels = labels
        self.feature_extractor = feature_extractor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)

        if image is None:
            features = np.zeros(109, dtype=np.float32)
        else:
            features = self.feature_extractor.extract_features(image)
            if features is None:
                features = np.zeros(109, dtype=np.float32)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        features = torch.tensor(features, dtype=torch.float32)

        return features, label


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    progress_bar = tqdm(train_loader, desc="Training")
    for features, labels in progress_bar:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * features.size(0)
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += features.size(0)

        current_acc = running_corrects.double() / total_samples
        progress_bar.set_postfix({'loss': loss.item(), 'acc': f'{current_acc:.4f}'})

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    return epoch_loss, epoch_acc.item()


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation")
        for features, labels in progress_bar:
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * features.size(0)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += features.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            current_acc = running_corrects.double() / total_samples
            progress_bar.set_postfix({'loss': loss.item(), 'acc': f'{current_acc:.4f}'})

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    return epoch_loss, epoch_acc.item(), all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(description='Train pose-based posture recognition model')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 64],
                        help='Hidden layer dimensions')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')

    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("\nLoading dataset")
    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = load_dataset(
        data_dir=args.data_dir, test_size=0.15, val_size=0.15
    )

    print("\nInitializing pose feature extractor")
    feature_extractor = PoseFeatureExtractor()

    print("\nExtracting pose features (this may take a while)")
    train_dataset = PoseDataset(train_paths, train_labels, feature_extractor)
    val_dataset = PoseDataset(val_paths, val_labels, feature_extractor)
    test_dataset = PoseDataset(test_paths, test_labels, feature_extractor)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    print("\nCreating pose-based classifier")
    model = create_pose_model(input_dim=109, hidden_dims=args.hidden_dims, num_classes=2, device=device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0

    print(f"\nStarting training for {args.epochs} epochs")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        val_loss, val_acc, val_preds, val_labels_list = validate(
            model, val_loader, criterion, device
        )
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        scheduler.step(val_loss)

        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(args.checkpoint_dir, 'best_pose_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, best_model_path)
            print(f"New best model saved! (Val Acc: {val_acc:.4f})")

    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    print("\nEvaluating on test set")
    test_loss, test_acc, test_preds, test_labels_list = validate(
        model, test_loader, criterion, device
    )
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    class_names = ['Bad', 'Good']

    print("\nClassification Report:")
    print(classification_report(test_labels_list, test_preds, target_names=class_names))


if __name__ == '__main__':
    main()
