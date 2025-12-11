import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from utils import load_dataset, create_dataloaders, save_checkpoint
from models.posture_model import create_model


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for inputs, labels in progress_bar:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += inputs.size(0)
        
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
        for inputs, labels in progress_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            current_acc = running_corrects.double() / total_samples
            progress_bar.set_postfix({'loss': loss.item(), 'acc': f'{current_acc:.4f}'})
    
    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    return epoch_loss, epoch_acc.item(), all_preds, all_labels


def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(val_accs, label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training history saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train posture recognition model')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--model_name', type=str, default='resnet18', 
                       choices=['resnet18', 'mobilenet_v2'], help='Model architecture')
    parser.add_argument('--image_size', type=int, default=224, help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', 
                       help='Directory to save checkpoints')
    parser.add_argument('--freeze_backbone', action='store_true', 
                       help='Freeze backbone layers (fine-tuning)')
    parser.add_argument('--no_augment', action='store_true', 
                       help='Disable data augmentation')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    print("\nLoading dataset")
    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = load_dataset(
        data_dir=args.data_dir, test_size=0.15, val_size=0.15
    )
    
    print("\nCreating data loaders")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_paths, val_paths, test_paths,
        train_labels, val_labels, test_labels,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        augment=not args.no_augment
    )
    
    print(f"\nCreating {args.model_name} model")
    model = create_model(
        num_classes=2,
        model_name=args.model_name,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
        device=device
    )
    
    model_info = model.get_model_info()
    print(f"Model info: {model_info}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    
    print(f"\nStarting training for {args.epochs} epochs")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        val_loss, val_acc, val_preds, val_labels_list = validate(
            model, val_loader, criterion, device
        )
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        scheduler.step(val_loss)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_acc, best_model_path)
            print(f"New best model saved! (Val Acc: {val_acc:.4f})")
        
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(model, optimizer, epoch, val_acc, checkpoint_path)

    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    history_path = os.path.join(args.checkpoint_dir, 'training_history.png')
    plot_training_history(train_losses, val_losses, train_accs, val_accs, history_path)
    
    print("\nEvaluating on test set")
    test_loss, test_acc, test_preds, test_labels_list = validate(
        model, test_loader, criterion, device
    )
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    class_names = ['Bad', 'Good']
    
    print("\nClassification Report:")
    print(classification_report(test_labels_list, test_preds, target_names=class_names))
    print(f"\nAll results saved to {args.checkpoint_dir}/")


if __name__ == '__main__':
    main()
