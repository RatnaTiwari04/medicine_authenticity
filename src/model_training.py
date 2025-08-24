import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import config
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
TRAIN_DIR = os.path.join(config.PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(config.PROCESSED_DATA_DIR, "validation")
MODEL_PATH = os.path.join(config.SAVED_MODELS_DIR, "best_model.pth")

# Create directories if they don't exist
os.makedirs(config.SAVED_MODELS_DIR, exist_ok=True)

# DEBUGGING FUNCTION: Check data distribution
def check_data_distribution():
    """Check if data is properly distributed and classes are balanced"""
    print("\n🔍 DEBUGGING: Checking data distribution...")
    
    train_authentic = len(os.listdir(os.path.join(TRAIN_DIR, "authentic")))
    train_counterfeit = len(os.listdir(os.path.join(TRAIN_DIR, "counterfeit")))
    val_authentic = len(os.listdir(os.path.join(VAL_DIR, "authentic")))
    val_counterfeit = len(os.listdir(os.path.join(VAL_DIR, "counterfeit")))
    
    print(f"Training - Authentic: {train_authentic}, Counterfeit: {train_counterfeit}")
    print(f"Validation - Authentic: {val_authentic}, Counterfeit: {val_counterfeit}")
    
    total_train = train_authentic + train_counterfeit
    total_val = val_authentic + val_counterfeit
    
    print(f"Training class balance: {train_authentic/total_train:.2%} authentic, {train_counterfeit/total_train:.2%} counterfeit")
    print(f"Validation class balance: {val_authentic/total_val:.2%} authentic, {val_counterfeit/total_val:.2%} counterfeit")
    
    return train_authentic, train_counterfeit

# DEBUGGING FUNCTION: Visualize sample images
def visualize_samples():
    """Visualize sample images from each class"""
    print("\n🔍 DEBUGGING: Visualizing sample images...")
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    
    # Sample authentic images
    authentic_dir = os.path.join(TRAIN_DIR, "authentic")
    authentic_files = os.listdir(authentic_dir)[:4]
    
    for i, filename in enumerate(authentic_files):
        img_path = os.path.join(authentic_dir, filename)
        img = Image.open(img_path)
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"Authentic: {filename[:15]}...")
        axes[0, i].axis('off')
    
    # Sample counterfeit images
    counterfeit_dir = os.path.join(TRAIN_DIR, "counterfeit")
    counterfeit_files = os.listdir(counterfeit_dir)[:4]
    
    for i, filename in enumerate(counterfeit_files):
        img_path = os.path.join(counterfeit_dir, filename)
        img = Image.open(img_path)
        axes[1, i].imshow(img)
        axes[1, i].set_title(f"Counterfeit: {filename[:15]}...")
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_images.png')
    print("Sample images saved as 'sample_images.png'")

# Improved transforms with stronger augmentation but careful normalization
transform = {
    "train": transforms.Compose([
        transforms.Resize((config.IMG_HEIGHT + 32, config.IMG_WIDTH + 32)),  # Slightly larger for cropping
        transforms.RandomCrop((config.IMG_HEIGHT, config.IMG_WIDTH)),        # Random crop
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    "val": transforms.Compose([
        transforms.Resize((config.IMG_HEIGHT, config.IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# Check if directories exist
if not os.path.exists(TRAIN_DIR):
    print(f"❌ Training directory not found: {TRAIN_DIR}")
    print("Please run data preprocessing first: python src/data_preprocessing.py")
    exit(1)

if not os.path.exists(VAL_DIR):
    print(f"❌ Validation directory not found: {VAL_DIR}")
    print("Please run data preprocessing first: python src/data_preprocessing.py")
    exit(1)

# Run debugging checks
train_auth, train_count = check_data_distribution()
visualize_samples()

# Datasets and loaders
try:
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform["train"])
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform["val"])
except Exception as e:
    print(f"❌ Error loading datasets: {e}")
    print("Make sure your data is properly organized in train/validation folders")
    exit(1)

# Calculate class weights for imbalanced data
class_counts = [train_auth, train_count]
total_samples = sum(class_counts)
class_weights = [total_samples / (len(class_counts) * count) for count in class_counts]
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"Class weights: {class_weights}")

# Use num_workers=0 on Windows to avoid multiprocessing issues
num_workers = 0 if os.name == 'nt' else 2
train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
                         num_workers=num_workers, pin_memory=True, persistent_workers=False)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, 
                       num_workers=num_workers, pin_memory=True, persistent_workers=False)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Classes: {class_names}")
print(f"Number of classes: {num_classes}")
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# DEBUGGING: Check first batch
def check_first_batch():
    """Check the first batch to ensure data is loaded correctly"""
    print("\n🔍 DEBUGGING: Checking first batch...")
    
    for inputs, labels in train_loader:
        print(f"Batch shape: {inputs.shape}")
        print(f"Label shape: {labels.shape}")
        print(f"Labels in first batch: {labels}")
        print(f"Unique labels: {torch.unique(labels)}")
        print(f"Input range: min={inputs.min():.3f}, max={inputs.max():.3f}")
        break

check_first_batch()

# Model: EfficientNetB0 transfer learning with improved architecture
print("🏗️ Creating EfficientNetB0 model...")
model = models.efficientnet_b0(weights='IMAGENET1K_V1')

# DON'T freeze all layers initially - unfreeze the last few blocks for better learning
for param in model.features[:-2].parameters():  # Freeze only early layers
    param.requires_grad = False

# Unfreeze the last 2 blocks of features for better feature learning
for param in model.features[-2:].parameters():
    param.requires_grad = True

# SIMPLIFIED CLASSIFIER: Start with simpler architecture that's less prone to overfitting
num_features = model.classifier[1].in_features
print(f"EfficientNet features: {num_features}")

model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(num_features, 256),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.2),
    nn.Linear(256, 1)
)

model = model.to(device)

# Since data is perfectly balanced, use standard BCE loss
criterion = nn.BCEWithLogitsLoss()

# Use different learning rates for different parts
backbone_params = []
classifier_params = []

for name, param in model.named_parameters():
    if 'classifier' in name:
        classifier_params.append(param)
    else:
        backbone_params.append(param)

# Higher learning rate for classifier, lower for backbone
optimizer = optim.AdamW([
    {'params': backbone_params, 'lr': config.LEARNING_RATE * 0.1},  # Lower LR for backbone
    {'params': classifier_params, 'lr': config.LEARNING_RATE}        # Higher LR for classifier
], weight_decay=0.01)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=1e-6)

# TensorBoard
writer = SummaryWriter("runs/medicine_experiment")
best_acc = 0.0

print(f"🚀 Starting training for {config.EPOCHS} epochs...")
print("-" * 60)

# Training loop with improved metrics tracking
train_losses = []
val_losses = []
train_accs = []
val_accs = []

for epoch in range(config.EPOCHS):
    print(f"\nEpoch {epoch+1}/{config.EPOCHS}")
    print("-" * 20)

    # Training phase
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    
    # Track predictions for debugging
    all_preds = []
    all_labels = []

    for inputs, labels in tqdm(train_loader, desc="Training"):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        labels = labels.float()

        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs).squeeze()
        
        # Calculate loss using logits (before sigmoid)
        loss = criterion(outputs, labels)
        
        # Apply sigmoid to get probabilities for prediction
        with torch.no_grad():
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        # Statistics
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels)
        total_samples += inputs.size(0)
        
        # Store for debugging
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    
    # Debug: Check prediction distribution
    unique_preds, pred_counts = np.unique(all_preds, return_counts=True)
    print(f"Training predictions - 0: {pred_counts[0] if 0 in unique_preds else 0}, "
          f"1: {pred_counts[1] if 1 in unique_preds else 0}")
    
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc.item())
    
    # Log training metrics
    writer.add_scalar("Loss/train", epoch_loss, epoch)
    writer.add_scalar("Accuracy/train", epoch_acc, epoch)
    writer.add_scalar("Learning_Rate", optimizer.param_groups[0]['lr'], epoch)

    # Validation phase
    model.eval()
    val_loss = 0.0
    val_corrects = 0
    val_total = 0
    
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Validation"):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            labels = labels.float()

            outputs = model(inputs).squeeze()
            
            # Apply sigmoid to get probabilities
            with torch.no_grad():
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
            
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            val_corrects += torch.sum(preds == labels)
            val_total += inputs.size(0)
            
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    val_loss = val_loss / val_total
    val_acc = val_corrects.double() / val_total
    
    val_losses.append(val_loss)
    val_accs.append(val_acc.item())
    
    # Debug: Check validation prediction distribution
    unique_val_preds, val_pred_counts = np.unique(val_preds, return_counts=True)
    print(f"Validation predictions - 0: {val_pred_counts[0] if 0 in unique_val_preds else 0}, "
          f"1: {val_pred_counts[1] if 1 in unique_val_preds else 0}")
    
    # Log validation metrics
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)

    print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'class_names': class_names,
            'model_architecture': 'efficientnet_b0',
            'class_weights': class_weights
        }, MODEL_PATH)
        print(f"✅ Saved best model with acc: {best_acc:.4f}")

    # Update learning rate
    scheduler.step()
    
    # Early stopping check (more lenient)
    if epoch > 10 and len(val_accs) > 5:
        # Check if validation accuracy has plateaued
        recent_accs = val_accs[-5:]  # Last 5 epochs
        if max(recent_accs) - min(recent_accs) < 0.02:  # Less than 2% improvement
            print("Early stopping: Validation accuracy plateaued")
            break
    
    # Plot training progress every 5 epochs
    if (epoch + 1) % 5 == 0:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Val Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='Train Acc')
        plt.plot(val_accs, label='Val Acc')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f'training_progress_epoch_{epoch+1}.png')
        plt.close()

# Fine-tuning phase with gradual unfreezing
if best_acc > 0.6:  # Only fine-tune if initial training was somewhat successful
    print("\n🔄 Starting fine-tuning phase...")
    
    # Unfreeze more layers gradually
    for param in model.features[-3:].parameters():
        param.requires_grad = True

    # Much lower learning rate for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE * 0.05, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-7)

    # Continue training for fewer epochs
    for epoch in range(config.EPOCHS, min(config.EPOCHS + 10, config.EPOCHS + 5)):
        print(f"\nFine-tuning Epoch {epoch+1}/{config.EPOCHS + 5}")
        
        # Training phase (similar to above but with unfrozen layers)
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        for inputs, labels in tqdm(train_loader, desc="Fine-tuning"):
            inputs, labels = inputs.to(device), labels.to(device)
            labels = labels.float()

            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            loss = criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # Smaller gradient clipping
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)
            total_samples += inputs.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects.double() / total_samples

        # Validation
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                labels = labels.float()

                outputs = model(inputs).squeeze()
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels)
                val_total += inputs.size(0)

        val_loss = val_loss / val_total
        val_acc = val_corrects.double() / val_total

        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save if better
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'class_names': class_names,
                'model_architecture': 'efficientnet_b0',
                'class_weights': class_weights
            }, MODEL_PATH)
            print(f"✅ Updated best model with acc: {best_acc:.4f}")

        scheduler.step()

writer.close()
print(f"\n🎉 Training complete!")
print(f"Best validation accuracy: {best_acc:.4f}")
print(f"Model saved to: {MODEL_PATH}")

# Final debugging summary
print("\n" + "="*50)
print("DEBUGGING SUMMARY:")
print("="*50)
print(f"Final validation accuracy: {best_acc:.4f}")
if best_acc < 0.6:
    print("⚠️  Low accuracy suggests potential issues:")
    print("   1. Check if images are correctly labeled")
    print("   2. Verify class balance in your dataset") 
    print("   3. Consider collecting more diverse training data")
    print("   4. Review image quality and preprocessing")
else:
    print("✅ Training appears successful!")