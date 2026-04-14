import os
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

from parameters import ModelConfig

class CIFAR10CDataset(Dataset):
    """
    Custom PyTorch Dataset for loading CIFAR-10-C NumPy arrays.
    The CIFAR-10-C dataset stores images as uint8 numpy arrays of shape (N, 32, 32, 3).
    """
    def __init__(self, data_path: str, labels_path: str, transform=None):
        self.data = np.load(data_path)
        self.labels = np.load(labels_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = self.data[idx]
        label = int(self.labels[idx])

        image = Image.fromarray(image)

        if self.transform:
            image = self.transform(image)
            
        return image, label


@torch.no_grad()
def run_test(model: nn.Module, test_loader: DataLoader, params: ModelConfig, device: torch.device) -> float:
    """
    Evaluates the trained model on the clean test dataset and calculates per-class accuracy.
    Returns the overall accuracy.
    """
    print(f"Loading best model weights from: {params.save_path}")
    try:
        model.load_state_dict(torch.load(params.save_path, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Could not load weights: {e}. Proceeding with current model weights.")
        
    model.eval()

    correct = 0
    n = 0
    class_correct = [0] * params.num_classes
    class_total   = [0] * params.num_classes

    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        
        preds = model(imgs).argmax(dim=1)
        
        correct += preds.eq(labels).sum().item()
        n += imgs.size(0)
        
        for p, t in zip(preds, labels):
            class_correct[t] += (p == t).item()
            class_total[t]   += 1

    overall_acc = correct / n
    print(f"\nClean Test Results")
    print(f"Overall accuracy: {overall_acc:.4f}  ({correct}/{n})\n")
    
    for i in range(params.num_classes):
        if class_total[i] > 0:
            acc = class_correct[i] / class_total[i]
            print(f"  Class {i}: {acc:.4f}  ({class_correct[i]}/{class_total[i]})")
        else:
            print(f"  Class {i}: N/A (0/0)")
            
    return overall_acc * 100.0


@torch.no_grad()
def run_robustness_test(model: nn.Module, params: ModelConfig, device: torch.device, transform) -> None:
    """
    Evaluates the model against all specified CIFAR-10-C corruptions.
    """
    print(f"\n--- Starting Robustness Evaluation on CIFAR-10-C ---")
    
    try:
        model.load_state_dict(torch.load(params.save_path, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Could not load weights: {e}. Proceeding with current model weights.")
        
    model.eval()

    # The labels file is shared across all corruptions
    labels_path = os.path.join(params.cifar_c_dir, 'labels.npy')
    
    if not os.path.exists(labels_path):
        print(f"Error: Could not find labels at {labels_path}. Please check your cifar_c_dir path.")
        return

    results = {}

    for corruption in params.corruptions:
        data_path = os.path.join(params.cifar_c_dir, f'{corruption}.npy')
        
        if not os.path.exists(data_path):
            print(f"Warning: Data for {corruption} not found at {data_path}. Skipping.")
            continue

        dataset = CIFAR10CDataset(data_path=data_path, labels_path=labels_path, transform=transform)
        dataloader = DataLoader(dataset, batch_size=params.batch_size, shuffle=False, num_workers=params.num_workers)
        
        correct = 0
        total = 0

        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            
            correct += preds.eq(labels).sum().item()
            total += imgs.size(0)

        acc = 100.0 * correct / total
        results[corruption] = acc
        print(f"Accuracy on {corruption:<20}: {acc:.2f}%")

    if results:
        mean_acc = sum(results.values()) / len(results)
        print(f"\nMean Accuracy across all evaluated corruptions: {mean_acc:.2f}%")