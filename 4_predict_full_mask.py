import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
import segmentation_models_pytorch as smp

# -----------------------------
# CONFIG
# -----------------------------
model_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\checkpoints"
input_image_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\data-general\testimgThassos.tif"
output_mask_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-RGB\results\testimgThassos-prediction2.tif"
tile_size = 256
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# LOAD MODEL
# -----------------------------
model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,
    in_channels=3,  # adjust if more bands
    classes=1
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# OPEN IMAGE
# -----------------------------
with rasterio.open(input_image_path) as src:
    meta = src.meta.copy()
    width, height = src.width, src.height
    bands = src.count

    # Prepare output array
    full_mask = np.zeros((height, width), dtype=np.uint8)

    # Loop over tiles
    for i in range(0, height, tile_size):
        for j in range(0, width, tile_size):
            h = min(tile_size, height - i)
            w = min(tile_size, width - j)

            window = Window(j, i, w, h)
            img_patch = src.read(window=window, out_dtype=np.float32)
            img_patch = np.clip(img_patch, 0, 255) / 255.0
            img_patch = np.moveaxis(img_patch, 0, -1)  # HWC

            # Resize patch if smaller than tile_size
            if img_patch.shape[0] != tile_size or img_patch.shape[1] != tile_size:
                import cv2
                img_patch = cv2.resize(img_patch, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)

            # Convert to tensor
            img_tensor = torch.from_numpy(np.moveaxis(img_patch, -1, 0)).unsqueeze(0).float().to(device)

            # Predict
            with torch.no_grad():
                pred = model(img_tensor)
                pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
                pred_mask = (pred_mask > 0.5).astype(np.uint8)

            # Resize back to original patch size if needed
            if h != tile_size or w != tile_size:
                pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # Place patch prediction into full mask
            full_mask[i:i+h, j:j+w] = pred_mask

# -----------------------------
# SAVE FULL MASK
# -----------------------------
meta.update(dtype=rasterio.uint8, count=1, compress='lzw')

with rasterio.open(output_mask_path, 'w', **meta) as dst:
    dst.write(full_mask, 1)

print(f"✅ Full-image prediction saved: {output_mask_path}")
