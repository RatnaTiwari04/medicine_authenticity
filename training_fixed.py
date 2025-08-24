# QUICK FIX - Create this as a new file: training_fixed.py
import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import config
import gc

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Clear GPU memory
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Paths
TRAIN_DIR = os.path.join(config.PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(config.PROCESSED_DATA_DIR, "validation")
MODEL_PATH = os.path.join(config.SAVED_MODELS_DIR, "best_model.pth")

# Create directories if they don't exist
os.makedirs(config.SAVED_MODELS_DIR, exist_ok=True)

# Simpler transforms to reduce memory usage
transform = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    "val": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# Datasets and loaders - REDUCED BATCH SIZE AND NO MULTIPROCESSING
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform["train"])
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform["val"])

# Use smaller batch size and no multiprocessing to avoid hanging
BATCH_SIZE = 16  # Reduced from 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                         num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                       num_workers=0, pin_memory=False)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Classes: {class_names}")
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# Simple model setup
model = models.efficientnet_b0(weights='IMAGENET1K_V1')
for param in model.features.parameters():
    param.requires_grad = False

num_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(num_features, 1),
    nn.Sigmoid()
)
model = model.to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# TensorBoard
writer = SummaryWriter("runs/medicine_experiment_fixed")
best_acc = 0.0

print("🚀 Starting FIXED training...")

# Training loop with memory management
for epoch in range(20):  # Reduced epochs for testing
    print(f"\nEpoch {epoch+1}/20")
    print("-" * 40)

    # Training
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    train_pbar = tqdm(train_loader, desc=f"Training E{epoch+1}")
    for batch_idx, (inputs, labels) in enumerate(train_pbar):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        preds = (outputs > 0.5).float()
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        # Stats
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += inputs.size(0)
        
        # Update progress bar
        current_acc = (running_corrects.double() / total_samples).item()
        train_pbar.set_postfix({'Loss': f'{loss.item():.3f}', 'Acc': f'{current_acc:.3f}'})
        
        # Memory cleanup every 20 batches
        if batch_idx % 20 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples

    # Validation with timeout protection
    model.eval()
    val_loss = 0.0
    val_corrects = 0
    val_total = 0

    print("Starting validation...")
    
    with torch.no_grad():
        val_pbar = tqdm(val_loader, desc=f"Validation E{epoch+1}")
        for batch_idx, (inputs, labels) in enumerate(val_pbar):
            try:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

                outputs = model(inputs)
                preds = (outputs > 0.5).float()
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                val_total += inputs.size(0)
                
                # Update progress
                current_acc = (val_corrects.double() / val_total).item()
                val_pbar.set_postfix({'Val_Loss': f'{loss.item():.3f}', 'Val_Acc': f'{current_acc:.3f}'})
                
                # Memory cleanup
                if batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"Validation batch {batch_idx} failed: {e}")
                continue

    if val_total > 0:  # Only calculate if we have validation data
        val_loss = val_loss / val_total
        val_acc = val_corrects.double() / val_total
        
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
                'class_names': class_names
            }, MODEL_PATH)
            print(f"✅ Saved best model with acc: {best_acc:.4f}")
    else:
        print("⚠️ No validation data processed")

    # Force cleanup after each epoch
    torch.cuda.empty_cache()
    gc.collect()

writer.close()
print("Training completed!")