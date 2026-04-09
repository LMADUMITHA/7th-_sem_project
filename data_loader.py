# data_loader.py
import os
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def get_data_loaders(dataset_path, batch_size=32):
    train_path = os.path.join(dataset_path, "train")
    val_path   = os.path.join(dataset_path, "val")
    test_path  = os.path.join(dataset_path, "test")

    # Image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    train_data = ImageFolder(root=train_path, transform=transform)
    val_data   = ImageFolder(root=val_path, transform=transform)
    test_data  = ImageFolder(root=test_path, transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data, batch_size=batch_size)
    test_loader  = DataLoader(test_data, batch_size=batch_size)

    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")

    return train_loader, val_loader, test_loader
