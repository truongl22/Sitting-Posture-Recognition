from pathlib import Path
from typing import Tuple, List
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


class PostureDataset(Dataset):
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label


def load_dataset(data_dir: str = "data", test_size: float = 0.15, val_size: float = 0.15,
                 random_seed: int = 42) -> Tuple[List[str], List[str], List[str], List[int], List[int], List[int]]:
    data_dir = Path(data_dir)
    good_dir = data_dir / "good"
    bad_dir = data_dir / "bad"
    image_paths = []
    labels = []
    
    if good_dir.exists():
        for person_folder in good_dir.iterdir():
            if person_folder.is_dir():
                for img_file in person_folder.glob("*.jpg"):
                    image_paths.append(str(img_file))
                    labels.append(1)
    
    if bad_dir.exists():
        for person_folder in bad_dir.iterdir():
            if person_folder.is_dir():
                for img_file in person_folder.glob("*.jpg"):
                    image_paths.append(str(img_file))
                    labels.append(0)
    
    print(f"Total images found: {len(image_paths)}")
    print(f"Good posture: {sum(labels)}")
    print(f"Bad posture: {len(labels) - sum(labels)}")
    
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths, labels, test_size=test_size, random_state=random_seed, stratify=labels
    )
    
    val_size_adjusted = val_size / (1 - test_size)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels, test_size=val_size_adjusted, 
        random_state=random_seed, stratify=train_val_labels
    )
    
    print(f"\nDataset split:")
    print(f"Train: {len(train_paths)} images")
    print(f"Validation: {len(val_paths)} images")
    print(f"Test: {len(test_paths)} images")
    
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def get_transforms(image_size: int = 224, augment: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = val_transform
    
    return train_transform, val_transform


def create_dataloaders(train_paths: List[str], val_paths: List[str], test_paths: List[str], train_labels: List[int],
                       val_labels: List[int], test_labels: List[int], batch_size: int = 32, num_workers: int = 4,
                       image_size: int = 224, augment: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_transform, val_transform = get_transforms(image_size, augment)
    train_dataset = PostureDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = PostureDataset(val_paths, val_labels, transform=val_transform)
    test_dataset = PostureDataset(test_paths, test_labels, transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def calculate_accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    _, preds = torch.max(outputs, dim=1)
    return (preds == labels).float().mean().item()


def save_checkpoint(model, optimizer, epoch, val_acc, filepath: str):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath: str, model, optimizer=None):
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint.get('val_acc', 0.0)
