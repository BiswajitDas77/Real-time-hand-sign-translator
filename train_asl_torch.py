"""
ASL Hand Sign - MobileNetV2 Training (PyTorch + CUDA + AMP)
Dataset : D:/Hand sign last/Train  (165k images, 28 classes)
Goal    : val_accuracy >= 95%, early stop on plateau (patience=3)
Output  : asl_mobilenetv2_best.pth  +  class_indices.json
"""

import os, json, time, copy, sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR   = os.getenv("ASL_TRAIN_DIR", os.path.join(BASE_DIR, "Train"))
IMG_SIZE    = 224
BATCH_SIZE  = 64           # fp16 on RTX 4050 handles 64 fine
EPOCHS_HEAD = 5            # freeze base, train classifier
EPOCHS_FINE = 20           # unfreeze last layers, fine-tune
LR_HEAD     = 1e-3
LR_FINE     = 1e-4
VAL_SPLIT   = 0.15
TARGET_ACC  = 0.95
PATIENCE    = 3
SAVE_PATH   = os.path.join(BASE_DIR, "asl_mobilenetv2_best.pth")
IDX_PATH    = os.path.join(BASE_DIR, "class_indices.json")
NUM_WORKERS = 0   # Windows: must be 0 without __main__ guard

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── Transforms ────────────────────────────────────────────────────────────────
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std),
])

# ── Dataset ───────────────────────────────────────────────────────────────────
print(f"\nLoading dataset from: {TRAIN_DIR}")
full_ds = datasets.ImageFolder(TRAIN_DIR)
class_names   = full_ds.classes
NUM_CLASSES   = len(class_names)
class_indices = full_ds.class_to_idx
print(f"Classes ({NUM_CLASSES}): {class_names}")

with open(IDX_PATH, "w") as f:
    json.dump(class_indices, f, indent=2)
print(f"Class indices saved -> {IDX_PATH}")

n_total = len(full_ds)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val
train_subset, val_subset = random_split(
    full_ds, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)
print(f"Train: {n_train:,}  |  Val: {n_val:,}")

# Apply transforms via wrapper
class TransformDataset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return self.transform(img), label

train_ds = TransformDataset(train_subset, train_tf)
val_ds   = TransformDataset(val_subset,   val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

# ── Model ─────────────────────────────────────────────────────────────────────
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
model   = models.mobilenet_v2(weights=weights)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Replace classifier head
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, NUM_CLASSES),
)
model = model.to(device)
print(f"\nMobileNetV2 loaded. Classifier: {model.classifier}")

# ── Training helpers ───────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
scaler    = GradScaler('cuda')   # AMP scaler

def run_epoch(loader, train=True, optimizer=None):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    desc = "Train" if train else "Val  "
    pbar = tqdm(loader, desc=desc, leave=False, file=sys.stderr,
                bar_format='{l_bar}{bar:30}{r_bar}')
    with torch.set_grad_enabled(train):
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
                with autocast('cuda'):
                    out  = model(imgs)
                    loss = criterion(out, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                with autocast('cuda'):
                    out  = model(imgs)
                    loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += out.argmax(1).eq(labels).sum().item()
            total      += imgs.size(0)
            pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total*100:.1f}%")
    pbar.close()
    return total_loss / total, correct / total


def train_phase(phase_name, num_epochs, lr, patience=None, start_at_95_check=True):
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    best_acc      = 0.0
    best_weights  = copy.deepcopy(model.state_dict())
    no_improve    = 0
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"  {phase_name}")
    print(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        te = time.time()
        tr_loss, tr_acc = run_epoch(train_loader, train=True,  optimizer=optimizer)
        va_loss, va_acc = run_epoch(val_loader,   train=False)
        scheduler.step(va_loss)

        elapsed = time.time() - te
        print(f"Epoch {epoch:02d}/{num_epochs} | "
              f"TrainLoss: {tr_loss:.4f}  TrainAcc: {tr_acc*100:.2f}% | "
              f"ValLoss: {va_loss:.4f}  ValAcc: {va_acc*100:.2f}% | "
              f"Time: {elapsed:.0f}s")

        if va_acc > best_acc:
            best_acc     = va_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, SAVE_PATH)
            print(f"  [Saved] New best val_accuracy: {best_acc*100:.2f}%")
            no_improve = 0
        else:
            no_improve += 1

        if start_at_95_check and va_acc >= TARGET_ACC:
            print(f"\nReached {va_acc*100:.2f}% >= {TARGET_ACC*100:.0f}%. Stopping!")
            break

        if patience and no_improve >= patience:
            print(f"\nNo improvement for {patience} epochs. Early stopping.")
            break

    model.load_state_dict(best_weights)
    print(f"\nPhase done in {(time.time()-t0)/60:.1f} min | Best val acc: {best_acc*100:.2f}%")
    return best_acc


# ── Phase 1: Head only ────────────────────────────────────────────────────────
best = train_phase("PHASE 1 - Classifier Head (base frozen)", EPOCHS_HEAD, LR_HEAD)

# ── Phase 2: Fine-tune last 3 blocks of MobileNetV2 ──────────────────────────
if best < TARGET_ACC:
    # Unfreeze last ~30 layers (features[14:] = last 4 inverted residual blocks)
    for layer in model.features[14:]:
        for param in layer.parameters():
            param.requires_grad = True
    # Always unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nUnfroze layers. Trainable params: {n_trainable:,}")

    best = train_phase("PHASE 2 - Fine-tuning (last 4 blocks unfrozen)",
                       EPOCHS_FINE, LR_FINE, patience=PATIENCE)

# ── Final report ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("TRAINING COMPLETE")
print(f"Best val accuracy : {best*100:.2f}%")
print(f"Model saved       -> {SAVE_PATH}")
print(f"Class indices     -> {IDX_PATH}")
print("="*60)
