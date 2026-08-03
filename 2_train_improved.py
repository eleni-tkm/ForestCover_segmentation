import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import rasterio
from tqdm import tqdm
import matplotlib.pyplot as plt
from torchmetrics.classification import (
    BinaryJaccardIndex, BinaryF1Score, BinaryPrecision, BinaryRecall, BinaryAccuracy
)

# -----------------------------
# CONFIG
# -----------------------------
images_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\images-RGB_B08_vilaDeRei"
masks_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\masks-RGB_B08_vilaDeRei"
checkpoint_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\checkpoints"

val_split = 0.2
batch_size = 4
num_epochs = 40
lr = 1e-4          # was 1e-5 - quite low for Adam from scratch; raised, paired with a scheduler below
weight_decay = 1e-5
skip_empty = True
patch_size = 150
seed = 42
device = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

os.makedirs(checkpoint_dir, exist_ok=True)

# -----------------------------
# NORMALIZATION
# -----------------------------
# Confirmed to match the predict script: fixed Sentinel-2 style reflectance scaling.
def normalize_multiband(img):
    return img / 10000.0

# -----------------------------
# DATASET
# -----------------------------
class ForestDataset(Dataset):
    """Loads (image, mask) patch pairs. Transform is set per-split via
    TransformWrapper below, NOT on this object directly, to avoid the
    shared-reference bug where both train/val splits silently end up with
    the same transform."""

    def __init__(self, images_dir, masks_dir, skip_empty=True):
        self.images = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.endswith(".tif")])
        self.masks = sorted([os.path.join(masks_dir, f) for f in os.listdir(masks_dir) if f.endswith(".tif")])
        assert len(self.images) == len(self.masks), "Mismatched image/mask counts"
        self.skip_empty = skip_empty

        if skip_empty:
            self._filter_empty_patches()

    def _filter_empty_patches(self):
        """Remove patches with empty masks or all-zero images."""
        valid_images, valid_masks = [], []
        print("Checking patches for empty areas...")
        for img_path, mask_path in zip(self.images, self.masks):
            with rasterio.open(mask_path) as msrc:
                mask = msrc.read(1)
            if mask.max() == 0:
                continue

            with rasterio.open(img_path) as isrc:
                img = isrc.read()
            if np.all(img == 0):
                continue

            valid_images.append(img_path)
            valid_masks.append(mask_path)

        removed = len(self.images) - len(valid_images)
        self.images, self.masks = valid_images, valid_masks
        print(f"Kept {len(valid_images)} valid patches ({removed} skipped)")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        with rasterio.open(self.images[idx]) as img_src:
            img = img_src.read(out_dtype=np.float32)
        img = normalize_multiband(img)
        img = np.moveaxis(img, 0, -1)  # HWC

        with rasterio.open(self.masks[idx]) as mask_src:
            mask = mask_src.read(1, out_dtype=np.uint8)
            mask = (mask > 0).astype(np.float32)
            mask = np.expand_dims(mask, axis=-1)

        return img, mask  # raw numpy - transform applied by wrapper


class TransformWrapper(Dataset):
    """Wraps a Subset (or any dataset) and applies its OWN transform,
    independent of any other wrapper around the same underlying dataset."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, mask = self.subset[idx]
        augmented = self.transform(image=img, mask=mask)
        img_t = augmented['image']
        mask_t = augmented['mask']
        if not torch.is_tensor(mask_t):
            mask_t = torch.from_numpy(mask_t)
        if mask_t.ndim == 3 and mask_t.shape[-1] == 1:
            mask_t = mask_t.permute(2, 0, 1)
        elif mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        return img_t.float(), mask_t.float()


# -----------------------------
# AUGMENTATIONS
# -----------------------------
train_transform = A.Compose([
    A.Resize(patch_size, patch_size),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(patch_size, patch_size),
    ToTensorV2()
])

# -----------------------------
# DATA SPLIT (fixed: each split gets its own transform, safely)
# -----------------------------
full_dataset = ForestDataset(images_dir, masks_dir, skip_empty=skip_empty)
val_size = int(len(full_dataset) * val_split)
train_size = len(full_dataset) - val_size
train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

train_dataset = TransformWrapper(train_subset, train_transform)
val_dataset = TransformWrapper(val_subset, val_transform)

# -----------------------------
# VISUAL CHECK (saved to file instead of blocking with plt.show())
# -----------------------------
idx = random.randint(0, len(train_dataset) - 1)
sample_img, sample_mask = train_dataset[idx]
img_np = sample_img.permute(1, 2, 0).cpu().numpy()
mask_np = sample_mask.squeeze().cpu().numpy()

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(img_np[..., [2, 1, 0]])
plt.title("RGB (scaled)")
plt.subplot(1, 3, 2)
plt.imshow(mask_np, cmap="gray")
plt.title("Mask")
plt.subplot(1, 3, 3)
plt.imshow(img_np[..., :3])
plt.imshow(mask_np, cmap="Greens", alpha=0.4)
plt.title("Overlay")
plt.tight_layout()
plt.savefig(os.path.join(checkpoint_dir, "sample_check.png"))
plt.show()

# -----------------------------
# DATALOADERS
# -----------------------------
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"Train patches: {len(train_dataset)}")
print(f"Val patches: {len(val_dataset)}")

# -----------------------------
# MODEL
# -----------------------------
model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,   # no ImageNet weights available for 4-band input
    in_channels=4,
    classes=1,
)
model.to(device)

# -----------------------------
# LOSS
# -----------------------------
# Dice alone can plateau/be unstable early in training on imbalanced masks.
# Combining with BCE gives a smoother gradient signal, especially early on.
dice_loss = smp.losses.DiceLoss(mode='binary')
bce_loss = torch.nn.BCEWithLogitsLoss()

def combined_loss(preds, masks):
    return 0.5 * dice_loss(preds, masks) + 0.5 * bce_loss(preds, masks)

optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

# -----------------------------
# METRICS
# -----------------------------
# IoU (Jaccard) is the standard segmentation metric, but on imbalanced
# forest/no-forest masks it's worth also tracking:
#  - Dice/F1: more sensitive to small object overlap than IoU
#  - Precision/Recall: tells you whether the model over- or under-predicts
#    forest cover, which IoU alone hides
iou_metric = BinaryJaccardIndex().to(device)
f1_metric = BinaryF1Score().to(device)
precision_metric = BinaryPrecision().to(device)
recall_metric = BinaryRecall().to(device)
acc_metric = BinaryAccuracy().to(device)

# -----------------------------
# TRAINING LOOP
# -----------------------------
train_losses, val_losses, val_ious = [], [], []
best_val_iou = 0.0
best_ckpt_path = os.path.join(checkpoint_dir, "unet_resnet50_4band_best.pth")
last_ckpt_path = os.path.join(checkpoint_dir, "unet_resnet50_4band_last.pth")

for epoch in range(num_epochs):
    model.train()
    running_train_loss = 0.0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = combined_loss(preds, masks)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item()

    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    model.eval()
    running_val_loss = 0.0
    iou_metric.reset(); f1_metric.reset(); precision_metric.reset(); recall_metric.reset(); acc_metric.reset()

    with torch.no_grad():
        for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = combined_loss(preds, masks)
            running_val_loss += loss.item()

            preds_bin = (torch.sigmoid(preds) > 0.5).int()
            masks_bin = masks.int()

            iou_metric.update(preds_bin, masks_bin)
            f1_metric.update(preds_bin, masks_bin)
            precision_metric.update(preds_bin, masks_bin)
            recall_metric.update(preds_bin, masks_bin)
            acc_metric.update(preds_bin, masks_bin)

    avg_val_loss = running_val_loss / len(val_loader)
    avg_val_iou = iou_metric.compute().item()
    avg_val_f1 = f1_metric.compute().item()
    avg_val_precision = precision_metric.compute().item()
    avg_val_recall = recall_metric.compute().item()
    avg_val_acc = acc_metric.compute().item()

    val_losses.append(avg_val_loss)
    val_ious.append(avg_val_iou)
    scheduler.step(avg_val_loss)

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
          f"Val IoU: {avg_val_iou:.4f} | Val F1: {avg_val_f1:.4f} | "
          f"Val Precision: {avg_val_precision:.4f} | Val Recall: {avg_val_recall:.4f} | "
          f"Val Acc: {avg_val_acc:.4f}")

    # Save best model by IoU, plus always overwrite "last"
    torch.save(model.state_dict(), last_ckpt_path)
    if avg_val_iou > best_val_iou:
        best_val_iou = avg_val_iou
        torch.save(model.state_dict(), best_ckpt_path)
        print(f"  -> New best model saved (Val IoU: {best_val_iou:.4f})")

# -----------------------------
# PLOT LEARNING CURVES
# -----------------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o')
plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss', marker='o')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training & Validation Loss')
plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs + 1), val_ious, label='Validation IoU', color='green', marker='o')
plt.xlabel('Epoch'); plt.ylabel('IoU'); plt.title('Validation IoU per Epoch')
plt.legend(); plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(checkpoint_dir, "training_curves.png"))
plt.show()

print(f"Training complete. Best Val IoU: {best_val_iou:.4f}")
print(f"Best model: {best_ckpt_path}")
print(f"Last model: {last_ckpt_path}")
