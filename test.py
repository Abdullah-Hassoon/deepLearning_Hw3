import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Import the dataclass for type hinting
from parameters import ModelConfig

@torch.no_grad()
def run_test(model: nn.Module, test_loader: DataLoader, params: ModelConfig, device: torch.device) -> None:
    """
    Evaluates the trained model on the test dataset and calculates per-class accuracy.
    """
    print(f"Loading best model weights from: {params.save_path}")
    # We use params.save_path (dataclass attribute access)
    model.load_state_dict(torch.load(params.save_path, map_location=device, weights_only=True))
    model.eval()

    correct = 0
    n = 0
    class_correct = [0] * params.num_classes
    class_total   = [0] * params.num_classes

    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        
        # Forward pass
        preds = model(imgs).argmax(dim=1)
        
        # Calculate overall accuracy metrics
        correct += preds.eq(labels).sum().item()
        n += imgs.size(0)
        
        # Calculate per-class accuracy metrics
        for p, t in zip(preds, labels):
            class_correct[t] += (p == t).item()
            class_total[t]   += 1

    print(f"\nTest Results")
    print(f"Overall accuracy: {correct/n:.4f}  ({correct}/{n})\n")
    
    for i in range(params.num_classes):
        # Prevent division by zero just in case a class is missing in a test subset
        if class_total[i] > 0:
            acc = class_correct[i] / class_total[i]
            print(f"  Class {i}: {acc:.4f}  ({class_correct[i]}/{class_total[i]})")
        else:
            print(f"  Class {i}: N/A (0/0)")