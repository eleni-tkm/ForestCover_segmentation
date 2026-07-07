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

# -----------------------------
# CONFIG
# -----------------------------
images_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\train\images"
masks_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\train\masks"

val_split = 0.2
batch_size = 4
num_epochs = 25
lr = 1e-4
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# DATASET
# -----------------------------
class ForestDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.endswith(".tif")])
        self.masks = sorted([os.path.join(masks_dir, f) for f in os.listdir(masks_dir) if f.endswith(".tif")])
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Read image
        with rasterio.open(self.images[idx]) as img_src:
            img = img_src.read(out_dtype=np.float32)
            img = np.clip(img, 0, 255) / 255.0  # normalize [0,1]
        img = np.moveaxis(img, 0, -1)  # (H, W, C)

        # Read mask
        with rasterio.open(self.masks[idx]) as mask_src:
            mask = mask_src.read(1, out_dtype=np.uint8)
            mask = (mask > 0).astype(np.float32)
            mask = np.expand_dims(mask, axis=-1)  # (H, W, 1)

        # Apply augmentations if defined
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float()
            mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        return img, mask

# -----------------------------
# AUGMENTATIONS
# -----------------------------
train_transform = A.Compose([
    A.Resize(256, 256),          # <-- Ensure consistent shape
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(256, 256),          # <-- Ensure consistent shape
    ToTensorV2()
])

# -----------------------------
# DATA SPLIT
# -----------------------------
full_dataset = ForestDataset(images_dir, masks_dir, transform=None)
val_size = int(len(full_dataset) * val_split)
train_size = len(full_dataset) - val_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Assign transforms
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

# -----------------------------
# ✅ VISUAL SANITY CHECK
# -----------------------------
idx = random.randint(0, len(train_dataset) - 1)
sample_img, sample_mask = train_dataset[idx]

# Convert tensors to numpy for plotting
img_np = sample_img.permute(1, 2, 0).cpu().numpy()
mask_np = sample_mask.squeeze().cpu().numpy()

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img_np)
plt.title("Image")

plt.subplot(1, 3, 2)
plt.imshow(mask_np, cmap="gray")
plt.title("Mask (Forest=1, Background=0)")

plt.subplot(1, 3, 3)
plt.imshow(img_np)
plt.imshow(mask_np, cmap="Greens", alpha=0.4)
plt.title("Overlay")

plt.tight_layout()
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
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
)
model.to(device)

# -----------------------------
# LOSS & OPTIMIZER
# -----------------------------
loss_fn = smp.losses.DiceLoss(mode='binary')
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
metric = smp.metrics.IoU(threshold=0.5)

# -----------------------------
# TRAINING LOOP
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = loss_fn(preds, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss, val_iou = 0, 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)

            val_loss += loss_fn(preds, masks).item()

            # Convert masks and predictions to int for metric
            preds_bin = (torch.sigmoid(preds) > 0.5).int()
            masks_int = masks.int()

            val_iou += metric(preds_bin, masks_int).item()


    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {train_loss/len(train_loader):.4f} | "
          f"Val Loss: {val_loss/len(val_loader):.4f} | "
          f"Val IoU: {val_iou/len(val_loader):.4f}")

# -----------------------------
# SAVE MODEL
# -----------------------------

torch.save(model.state_dict(), r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\checkpoints\unet_resnet50_thasos_aug.pth")
print("✅ Model saved to checkpoints/unet_resnet50_thasos_aug.pth")
