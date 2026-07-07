import os
import torch
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

# -----------------------------
# CONFIG
# -----------------------------
images_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\train\images"
masks_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\train\masks"
model_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\checkpoints\unet_resnet50_thasos_aug.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# LOAD MODEL
# -----------------------------
model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,  # pretrained already loaded
    in_channels=3,
    classes=1
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# HELPER FUNCTION TO LOAD IMAGE & MASK
# -----------------------------
def load_image_mask(image_path, mask_path):
    with rasterio.open(image_path) as src:
        img = src.read(out_dtype=np.float32)
        img = np.clip(img, 0, 255) / 255.0
    img = np.moveaxis(img, 0, -1)  # (H, W, C)
    
    with rasterio.open(mask_path) as src:
        mask = src.read(1, out_dtype=np.uint8)
        mask = (mask > 0).astype(np.float32)
    return img, mask

# -----------------------------
# PICK A FEW IMAGES FOR PREDICTION
# -----------------------------
image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".tif")])
mask_files = sorted([f for f in os.listdir(masks_dir) if f.endswith(".tif")])

# Example: take first 3 images
num_examples = 3

for i in range(num_examples):
    img_path = os.path.join(images_dir, image_files[i])
    mask_path = os.path.join(masks_dir, mask_files[i])
    
    img_np, mask_np = load_image_mask(img_path, mask_path)
    
    # Convert to tensor and add batch dimension
    img_tensor = torch.from_numpy(np.moveaxis(img_np, -1, 0)).unsqueeze(0).float().to(device)
    
    # Predict
    with torch.no_grad():
        pred = model(img_tensor)
        pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
        pred_mask = (pred_mask > 0.5).astype(np.float32)
    
    # -----------------------------
    # PLOT IMAGE, MASK, PREDICTION
    # -----------------------------
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_np)
    plt.title("Original Image")
    
    plt.subplot(1, 3, 2)
    plt.imshow(mask_np, cmap="gray")
    plt.title("Ground Truth Mask")
    
    plt.subplot(1, 3, 3)
    plt.imshow(img_np)
    plt.imshow(pred_mask, cmap="Greens", alpha=0.4)
    plt.title("Prediction Overlay")
    
    plt.tight_layout()
    plt.show()
