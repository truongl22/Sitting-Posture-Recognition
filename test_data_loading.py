from utils import load_dataset, create_dataloaders
from pathlib import Path


def test_data_loading():
    data_dir = Path("data")
    if not data_dir.exists():
        print("ERROR: 'data' directory not found!")
        return False
    
    good_dir = data_dir / "good"
    bad_dir = data_dir / "bad"
    
    if not good_dir.exists():
        print("'data/good' directory not found!")
    if not bad_dir.exists():
        print("'data/bad' directory not found!")
    
    try:
        print("\n1. Loading dataset")
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = load_dataset(
            data_dir="data", test_size=0.15, val_size=0.15
        )
        print("Dataset loaded successfully!")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return False

    if len(train_paths) == 0:
        print("No training data found!")
        return False
    
    try:
        print("\n2. Creating data loaders")
        train_loader, val_loader, test_loader = create_dataloaders(
            train_paths, val_paths, test_paths,
            train_labels, val_labels, test_labels,
            batch_size=4,
            num_workers=0,
            image_size=224,
            augment=True
        )
        print("Data loaders created successfully!")
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        return False
    
    try:
        print("\n3.Testing batch loading")
        train_iter = iter(train_loader)
        images, labels = next(train_iter)
        print(f"Batch loaded successfully!")
        print(f"Batch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Label values: {labels.tolist()}")
    except Exception as e:
        print(f"Error loading batch: {e}")
        return False

    print("All tests passed! ✓")
    print("\nYou can now proceed with training:")
    print("  python train.py --epochs 20 --batch_size 32")
    return True

if __name__ == '__main__':
    test_data_loading()
