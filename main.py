import random
import ssl
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision import models

from parameters import get_params, ModelConfig

from train import run_training
from test import run_test

# Fix for macOS SSL certificate verification error when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(config: ModelConfig) -> nn.Module:
    """
    Loads and modifies the pre-trained ResNet-18 model based on the selected option.
    """
    # transfer learning section of the homework
    if config.homework_sec_num == 1:
        # Load pre-trained ResNet-18 
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if config.homework2_p1_option == 1:
            print("Model Setup: Option 1 (Freeze early layers, resize images)")
            # Freeze weights
            for param in model.parameters():
                param.requires_grad = False

            # Replace final FC layer 
            model.fc = nn.Linear(model.fc.in_features, config.num_classes)
            
        elif config.homework2_p1_option == 2:
            print("Model Setup: Option 2 (Modify early layers, fine-tune)")
            # Modify early layers for 32x32 inputs
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
            # Replace final FC layer 
            model.fc = nn.Linear(model.fc.in_features, config.num_classes)
        else:
            raise ValueError("Invalid option. Please choose 1 or 2.")
    # Knowledge Distillation
    elif config.homework_sec_num == 2:
        print("Building Teacher Model (ResNet-18) from scratch...")

        model = models.resnet18(weights=None)
    
        
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    
        # Set the final output layer to 10 classes
        model.fc = nn.Linear(model.fc.in_features, config.num_classes)

    return model

def build_mobilenet_student(num_classes: int = 10) -> nn.Module:
    """
    Builds a MobileNetV2 model from scratch for CIFAR-10 classification.
    """
    print("Building Student Model (MobileNetV2) from scratch...")
    
    # weights=None ensures we are training entirely from scratch
    model = models.mobilenet_v2(weights=None)
    
    # Modify the very first layer for native 32x32 CIFAR-10 inputs
    # Original is stride=2, padding=1. We change stride to 1 to preserve resolution.
    model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
    
    # Replace the final classifier layer for 10 classes
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    
    return model


def main():
    params = get_params()

    set_seed(params.seed)
    print(f"Seed set to: {params.seed}")

    
    if params.homework2_p1_option == 1:
        # Option 1 resizing CIFAR-10 to match ImageNet sizes 
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2023, 0.1994, 0.2010)
                )
        ])
    else:
        # Option 2 uses native 32x32 size 
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2023, 0.1994, 0.2010)
            )
        ])

    # load the dataset
    train_dataset = torchvision.datasets.CIFAR10(
        root=params.data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=params.data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=params.batch_size, shuffle=True, num_workers=params.num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=params.batch_size, shuffle=False, num_workers=params.num_workers
    )

    device = torch.device(
        params.device if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    model = build_model(params).to(device)
   

    if params.mode in ("train", "both"):
        run_training(model, train_loader, test_loader, params, device=device)

    if params.mode in ("test", "both"):
        run_test(model, test_loader, params, device=device)


if __name__ == "__main__":
    main()