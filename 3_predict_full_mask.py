import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
import segmentation_models_pytorch as smp

# -----------------------------
# CONFIG
# -----------------------------
model_path = r"C:\Users\HP-122024\Desktop\test\RGB+B08_THASSOS\checkpoints\unet_resnet50_4band_best.pth"
input_image_path = r"C:\Users\HP-122024\Desktop\test\merged.tif"
output_mask_path = r"C:\Users\HP-122024\Desktop\test\RGB+B08_THASSOS\predicted_mask.tif"

tile_size = 512
overlap = 0.5
stride = int(tile_size * (1 - overlap))  # e.g. 256 for 50% overlap
device = "cuda" if torch.cuda.is_available() else "cpu"

# Minimum accumulated weight before we trust a pixel's blended value.
# Prevents division by ~0 at the image border where the Gaussian weight
# window trails off and coverage is thin.
MIN_WEIGHT = 1e-6

# -----------------------------
# LOAD MODEL
# -----------------------------
model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,
    in_channels=4,  # 4-band input
    classes=1
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# NORMALIZATION
# -----------------------------
# IMPORTANT: this MUST match whatever normalization you used at training time,
# or predictions will be systematically wrong/noisy even with tiling fixed.
#
# Option A: fixed reflectance scaling (e.g. Sentinel-2 style, values 0-10000)
def normalize_patch(img):
    return img / 10000.0

# Option B: global per-band min-max (uncomment BAND_MIN/MAX block below and
# use this instead, if that's what you trained with)
# def normalize_patch(img):
#     img = np.clip(img, BAND_MIN_VALUES[:, None, None], BAND_MAX_VALUES[:, None, None])
#     return (img - BAND_MIN_VALUES[:, None, None]) / (BAND_MAX_VALUES[:, None, None] - BAND_MIN_VALUES[:, None, None])

# with rasterio.open(input_image_path) as src:
#     img_full = src.read(out_dtype=np.float32)
# BAND_MIN_VALUES = img_full.reshape(img_full.shape[0], -1).min(axis=1)
# BAND_MAX_VALUES = img_full.reshape(img_full.shape[0], -1).max(axis=1)
# del img_full  # free memory, we only needed it for min/max

# -----------------------------
# OPEN IMAGE, GET DIMENSIONS
# -----------------------------
with rasterio.open(input_image_path) as src:
    meta = src.meta.copy()
    width, height = src.width, src.height
    bands = src.count

# -----------------------------
# PREPARE OUTPUT ARRAYS
# -----------------------------
full_mask = np.zeros((height, width), dtype=np.float32)
weight_mask = np.zeros((height, width), dtype=np.float32)  # for blending overlapping patches

# -----------------------------
# TILE GRID (fixed: use `stride`, not `tile_size - overlap`)
# -----------------------------
def make_steps(total, tile, step):
    """Step positions covering [0, total) with the given tile/step size,
    guaranteeing the final tile is flush with the far edge (no gap)."""
    if total <= tile:
        return [0]
    steps = list(range(0, total - tile + 1, step))
    if steps[-1] != total - tile:
        steps.append(total - tile)
    return steps

y_steps = make_steps(height, tile_size, stride)
x_steps = make_steps(width, tile_size, stride)


def create_weight(tile_size):
    # Create a 2D Gaussian weight map, higher in the center, tapering at edges.
    sigma = tile_size / 8
    ax = np.linspace(-(tile_size - 1) / 2., (tile_size - 1) / 2., tile_size)
    xx, yy = np.meshgrid(ax, ax)
    weight = np.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
    weight /= weight.max()
    return weight

weight_patch = create_weight(tile_size)

# -----------------------------
# PREDICT PATCHES WITH OVERLAP
# -----------------------------
with rasterio.open(input_image_path) as src:
    for y in y_steps:
        for x in x_steps:
            h = min(tile_size, height - y)
            w = min(tile_size, width - x)

            window = Window(x, y, w, h)
            img_patch = src.read(window=window, out_dtype=np.float32)
            img_patch = normalize_patch(img_patch)
            img_patch = np.moveaxis(img_patch, 0, -1)  # HWC

            # Pad patch to tile_size if needed (only happens for partial
            # tiles at the very edge of the raster, if any remain)
            pad_h = tile_size - img_patch.shape[0]
            pad_w = tile_size - img_patch.shape[1]
            if pad_h > 0 or pad_w > 0:
                img_patch = np.pad(
                    img_patch,
                    ((0, pad_h), (0, pad_w), (0, 0)),
                    mode='reflect'
                )

            # To tensor
            img_tensor = torch.from_numpy(np.moveaxis(img_patch, -1, 0)).unsqueeze(0).float().to(device)

            # Predict
            with torch.no_grad():
                pred = model(img_tensor)
                pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
                pred_mask = pred_mask[:h, :w]  # crop padding if added

            # Blend into full mask
            full_mask[y:y + h, x:x + w] += pred_mask * weight_patch[:h, :w]
            weight_mask[y:y + h, x:x + w] += weight_patch[:h, :w]

# -----------------------------
# NORMALIZE BY WEIGHT (guarding against near-zero divisor)
# -----------------------------
safe_weight = np.clip(weight_mask, MIN_WEIGHT, None)
full_mask /= safe_weight
full_mask_bin = (full_mask > 0.5).astype(np.uint8)

# -----------------------------
# SAVE FULL MASK
# -----------------------------
meta.update(dtype=rasterio.uint8, count=1, compress='lzw')

with rasterio.open(output_mask_path, 'w', **meta) as dst:
    dst.write(full_mask_bin, 1)

print(f"Full-image smooth prediction saved: {output_mask_path}")
