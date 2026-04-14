import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class AugMixDataset(Dataset):
    """
    Dataset wrapper to perform AugMix data augmentation.
    Returns the clean image and two uniquely augmented versions of the image.
    """
    def __init__(self, dataset, preprocess):
        self.dataset = dataset
        self.preprocess = preprocess
        
        # Built-in PyTorch AugMix transform 
        # (It applies the augmentations and mixes them)
        self.augmix_transform = transforms.Compose([
            transforms.AugMix(severity=3, mixture_width=3, chain_depth=-1, alpha=1.0, all_ops=False),
            self.preprocess
        ])

    def __getitem__(self, i):
        img, label = self.dataset[i]
        
        # JSD requires 3 versions: 1 clean, 2 augmented
        im_clean = self.preprocess(img)
        im_aug1 = self.augmix_transform(img)
        im_aug2 = self.augmix_transform(img)
        
        return im_clean, im_aug1, im_aug2, label

    def __len__(self):
        return len(self.dataset)

def run_augmix_training(model: nn.Module, train_loader, val_loader, params, device, patience: int = 5) -> dict:
    """
    Fine-tunes the model using the AugMix consistency loss (Jensen-Shannon Divergence).
    Includes validation evaluation and early stopping.
    Returns a dictionary containing training and validation history.
    """
    # Use SGD with momentum and weight decay as is standard for CIFAR/ResNet
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params.epochs)
    
    criterion = nn.CrossEntropyLoss()
    
    # Initialize the history dictionary
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    augmix_save_path = params.save_path.replace('.pth', '_augmix.pth')
    
    # Early stopping trackers
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    print(f"--- Starting AugMix Fine-Tuning for up to {params.epochs} Epochs ---")
    
    for epoch in range(params.epochs):
        # ==========================
        # TRAINING PHASE
        # ==========================
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (images_clean, images_aug1, images_aug2, labels) in enumerate(train_loader):
            images_clean = images_clean.to(device)
            images_aug1 = images_aug1.to(device)
            images_aug2 = images_aug2.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward passes
            logits_clean = model(images_clean)
            logits_aug1 = model(images_aug1)
            logits_aug2 = model(images_aug2)
            
            # 1. Standard Cross Entropy Loss on clean images
            loss_clean = criterion(logits_clean, labels)
            
            # 2. Jensen-Shannon Divergence (JSD) Consistency Loss
            p_clean = F.softmax(logits_clean, dim=1)
            p_aug1 = F.softmax(logits_aug1, dim=1)
            p_aug2 = F.softmax(logits_aug2, dim=1)
            
            p_mixture = torch.clamp((p_clean + p_aug1 + p_aug2) / 3.0, 1e-7, 1.0).log()
            
            kl_clean = F.kl_div(p_mixture, p_clean, reduction='batchmean')
            kl_aug1 = F.kl_div(p_mixture, p_aug1, reduction='batchmean')
            kl_aug2 = F.kl_div(p_mixture, p_aug2, reduction='batchmean')
            
            jsd_loss = (kl_clean + kl_aug1 + kl_aug2) / 3.0
            loss = loss_clean + 12 * jsd_loss
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate training accuracy (based on clean images)
            preds = logits_clean.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            
        scheduler.step()
        
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100.0 * correct / total
        
        # ==========================
        # VALIDATION PHASE
        # ==========================
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for val_images, val_labels in val_loader:
                val_images = val_images.to(device)
                val_labels = val_labels.to(device)
                
                val_logits = model(val_images)
                val_loss = criterion(val_logits, val_labels)
                
                val_running_loss += val_loss.item()
                val_preds = val_logits.argmax(dim=1)
                val_correct += val_preds.eq(val_labels).sum().item()
                val_total += val_labels.size(0)
                
        epoch_val_loss = val_running_loss / len(val_loader)
        epoch_val_acc = 100.0 * val_correct / val_total
        
        # Append to history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch [{epoch+1}/{params.epochs}] "
              f"| Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% "
              f"| Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%")
        
        # ==========================
        # EARLY STOPPING & SAVING
        # ==========================
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), augmix_save_path)
            print(f" --> Best validation loss improved. Saving model to: {augmix_save_path}")
        else:
            epochs_no_improve += 1
            print(f" --> No improvement in validation loss for {epochs_no_improve} epoch(s).")
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs!")
                break
                
    print("\nAugMix training finished!")
    return history