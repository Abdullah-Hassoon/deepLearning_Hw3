import torch
import torch.nn as nn
import torch.nn.functional as F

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
        
        # After two 2x2 poolings, the 32x32 image becomes 8x8
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x