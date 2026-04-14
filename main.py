import random
import ssl
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision import models
import torch.nn.functional as F

import matplotlib.pyplot as plt
import os

from train import AugMixDataset, run_augmix_training
from parameters import get_params, ModelConfig
from test import run_test, run_robustness_test 

# Fix for macOS SSL certificate verification error when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class NormalizeLayer(nn.Module):
    """
    A PyTorch module that normalizes images. 
    We wrap the model with this so we can compute adversarial attacks 
    in the [0, 1] pixel space, but feed properly normalized data to the model.
    """
    def __init__(self, mean, std):
        super(NormalizeLayer, self).__init__()
        self.register_buffer('mean', torch.Tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.Tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class SimpleCNN(nn.Module):
    """
    A lightweight CNN student model for CIFAR-10 classification.
    """
    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        # Input: 3x32x32 -> Output: 32x32x32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        # Input: 32x16x16 -> Output: 64x16x16
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def pgd_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, 
               eps: float, alpha: float, steps: int, norm: str = 'linf') -> torch.Tensor:
    """
    Generates PGD adversarial examples.
    Assumes 'images' are in the [0, 1] range and 'model' includes normalization.
    """
    # Clone images and detach so we can track gradients on the perturbation
    adv_images = images.clone().detach()
    adv_images.requires_grad = True

    for _ in range(steps):
        adv_images.requires_grad = True
        
        # Forward pass
        outputs = model(adv_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        # Calculate gradients
        model.zero_grad()
        loss.backward()
        
        with torch.no_grad():
            if norm == 'linf':
                # L-infinity norm update: take the sign of the gradient
                adv_images = adv_images + alpha * adv_images.grad.sign()
                # Clip perturbation to epsilon ball
                eta = torch.clamp(adv_images - images, min=-eps, max=eps)
                adv_images = torch.clamp(images + eta, min=0, max=1).detach()
                
            elif norm == 'l2':
                # L2 norm update: normalize the gradient
                grad = adv_images.grad
                grad_norms = torch.norm(grad.view(grad.shape[0], -1), p=2, dim=1) + 1e-10
                grad = grad / grad_norms.view(-1, 1, 1, 1)
                
                adv_images = adv_images + alpha * grad
                
                # Clip perturbation to L2 epsilon ball
                eta = adv_images - images
                eta_norms = torch.norm(eta.view(eta.shape[0], -1), p=2, dim=1)
                factor = torch.min(torch.ones_like(eta_norms), eps / (eta_norms + 1e-10))
                eta = eta * factor.view(-1, 1, 1, 1)
                adv_images = torch.clamp(images + eta, min=0, max=1).detach()
            else:
                raise ValueError("Norm must be 'linf' or 'l2'")

    return adv_images

@torch.no_grad()
def evaluate_adversarial_robustness(model: nn.Module, dataloader, device, 
                                    eps: float, alpha: float, steps: int, norm: str):
    """
    Evaluates the model's accuracy on PGD adversarial examples.
    """
    model.eval()
    correct = 0
    total = 0
    
    print(f"--- Evaluating PGD-{steps} ({norm}, eps={eps:.4f}) ---")
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        # Temporarily enable gradients just for the attack generation
        with torch.enable_grad():
            adv_images = pgd_attack(model, images, labels, eps, alpha, steps, norm)
            
        # Evaluate model on the generated adversarial images
        outputs = model(adv_images)
        preds = outputs.argmax(dim=1)
        
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    acc = 100.0 * correct / total
    print(f"Adversarial Accuracy: {acc:.2f}%\n")
    return acc


def build_model(config: ModelConfig) -> nn.Module:
    """
    Builds the skeleton of the requested model so weights can be loaded into it.
    """
    if config.model == "cnn":
        print("Building Simple CNN architecture...")
        model = SimpleCNN(num_classes=config.num_classes)
        
    elif config.model == "mobilenet":
        print("Building MobileNetV2 architecture...")
        model = models.mobilenet_v2(weights=None)
        
        model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)

        for block_idx in [2, 4]:
            if isinstance(model.features[block_idx].conv[1][0], nn.Conv2d):
                model.features[block_idx].conv[1][0].stride = (1, 1)

        model.classifier[0] = nn.Dropout(p=0.1)
        model.classifier[1] = nn.Linear(model.last_channel, config.num_classes)
        
    elif config.model == "resnet":
        # Check the config to see if we should load default ImageNet weights
        # If true, load DEFAULT weights. If false, load None (random initialization).
        use_weights = models.ResNet18_Weights.DEFAULT if config.pretrained else None
        
        print(f"Building ResNet-18 architecture... (Pretrained ImageNet Weights: {config.pretrained})")
        model = models.resnet18(weights=use_weights)
        
        # Modify for CIFAR-10 native resolution (32x32)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

        # Set the final output layer to 10 classes
        model.fc = nn.Linear(model.fc.in_features, config.num_classes)
        
    else:
        raise ValueError(f"Invalid model selection: {config.model}. Choose 'cnn', 'mobilenet', or 'resnet'.")

    return model

def plot_training_history(history: dict, save_path: str = "training_curves.png"):
    """
    Plots the training loss and accuracy from the history dictionary.
    
    Args:
        history (dict): Dictionary containing 'train_loss' and 'train_acc' lists.
        save_path (str): File path to save the resulting plot image.
    """
    # Generate an x-axis for the epochs (1, 2, 3, ...)
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create a figure with two subplots side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # --- Plot 1: Training Loss ---
    ax1.plot(epochs, history['train_loss'], color='tab:blue', marker='o', linestyle='-', linewidth=2)
    ax1.set_title('Training Loss Over Epochs', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross-Entropy + JSD Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # --- Plot 2: Training Accuracy ---
    ax2.plot(epochs, history['train_acc'], color='tab:orange', marker='s', linestyle='-', linewidth=2)
    ax2.set_title('Training Accuracy Over Epochs', fontsize=14)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    # Adjust layout so things don't overlap
    plt.tight_layout()
    
    # Save the figure to disk (highly recommended when running on servers)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nTraining curves successfully saved to: {save_path}")
    
    # Close the plot to free up memory
    plt.close()

def main():
    params = get_params()

    set_seed(params.seed)
    print(f"Seed set to: {params.seed}")

    # Unified transform for all models: NO resizing, just native CIFAR-10 (32x32)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
    ])

    device = torch.device(
        params.device if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    # WE MUST ALWAYS BUILD THE MODEL SKELETON
    model = build_model(params).to(device)
    
    if params.mode == "train_augmix":
        base_train_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=None
        )
        
        augmix_dataset = AugMixDataset(dataset=base_train_dataset, preprocess=transform)
        train_loader = DataLoader(
            augmix_dataset, 
            batch_size=params.batch_size, 
            shuffle=True, 
            num_workers=params.num_workers
        )
        
        history = run_augmix_training(model, train_loader, params, device)

        plot_name = f"{params.model}_augmix_training_curves.png"
        plot_training_history(history, save_path=plot_name)
        
    elif params.mode == "test_corrupted":
        run_robustness_test(model, params, device=device, transform=transform)

    # Note: To re-evaluate the clean data as requested in Task 2, you might also want a standard test mode:
    elif params.mode == "test_clean":
        test_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform
        )
        test_loader = DataLoader(test_dataset, batch_size=params.batch_size, shuffle=False)
        run_test(model, test_loader, params, device)
    elif params.mode == "test_adv":
        # 1. Transform MUST NOT normalize here. Just ToTensor to get [0, 1] range.
        transform_adv = transforms.Compose([
            transforms.ToTensor()
        ])
        
        test_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform_adv
        )
        test_loader = DataLoader(test_dataset, batch_size=params.batch_size, shuffle=False)
        
        # 2. Wrap the loaded skeleton model with the Normalization Layer
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        wrapped_model = nn.Sequential(
            NormalizeLayer(mean, std),
            model
        ).to(device)
        
        # 3. Load your specific saved weights into the inner model
        if os.path.exists(params.save_path):
            # Load into wrapped_model[1] which is the actual ResNet
            wrapped_model[1].load_state_dict(torch.load(params.save_path, map_location=device, weights_only=True))
            print(f"Loaded weights from {params.save_path}")
        else:
            print(f"Warning: {params.save_path} not found.")

        # 4. Run L-infinity PGD (eps = 4/255)
        print("Testing L-infinity Norm Attack...")
        evaluate_adversarial_robustness(
            wrapped_model, test_loader, device, 
            eps=4/255, alpha=1/255, steps=20, norm='linf'
        )
        
        # 5. Run L-2 PGD (eps = 0.25)
        print("Testing L-2 Norm Attack...")
        evaluate_adversarial_robustness(
            wrapped_model, test_loader, device, 
            eps=0.25, alpha=0.05, steps=20, norm='l2'
        )


if __name__ == "__main__":
    main()