import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim

from parameters import ModelConfig


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer, 
                    criterion: nn.Module, device: str, log_interval: int):
    """
    Trains the model for a single epoch.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass 
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * images.size(0)
        correct    += outputs.argmax(1).eq(labels).sum().item()
        n          += images.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(f"  [{batch_idx+1}/{len(loader)}] "
                  f"loss: {total_loss/n:.4f}  acc: {correct/n:.4f}")
    # return the epcoh loss and acc
    return total_loss / n, correct / n


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.detach().item() * imgs.size(0)
            correct    += out.argmax(1).eq(labels).sum().item()
            n          += imgs.size(0)
    # return  val_loss, val_acc
    return total_loss / n, correct / n

def run_training(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, 
                 params: ModelConfig, device: torch.device):
    """
    Manages the full training loop, including validation and early stopping.
    Note: I added train_loader and val_loader to the signature so you don't 
    have to rebuild your datasets inside this function!
    """
    # Setup Optimizer and Loss Function
    # For transfer learning, sometimes different learning rates are used for different layers, 
    # but a standard Adam optimizer is a great starting point.
    optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=params.label_smoothing)

    # Early Stopping tracking variables
    best_val_loss = float('inf')
    patience = 3  # You can move this to your ModelConfig later!
    patience_counter = 0
    best_model_weights = copy.deepcopy(model.state_dict())

    print(f"Starting training")

    for epoch in range(1, params.epochs + 1):
        print(f"\n--- Epoch {epoch}/{params.epochs} ---")
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model=model, 
            loader=train_loader, 
            optimizer=optimizer, 
            criterion=criterion, 
            device=device, 
            log_interval=params.log_interval
        )
        
        # Validate
        val_loss, val_acc = validate(
            model=model, 
            loader=val_loader, 
            criterion=criterion, 
            device=device
        )
        
        print(f"Train Loss: {train_loss:.4f}, train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Early Stopping Logic
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_weights = copy.deepcopy(model.state_dict())
            
            # Save the physical file
            torch.save(model.state_dict(), params.save_path)
        else:
            patience_counter += 1

            
            if patience_counter >= patience:
                print("\nEarly stopping triggered.")
                break

    # Load the best model weights back into the model before returning
    print("Training complete. Loading best model weights.")
    model.load_state_dict(best_model_weights)
    
