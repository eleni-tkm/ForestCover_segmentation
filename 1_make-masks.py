import os
import rasterio
from rasterio import features
from rasterio.windows import Window
from rasterio.transform import Affine
import geopandas as gpd
import numpy as np
from math import ceil

# -----------------------------
# 1️⃣ Paths
# -----------------------------
#image_path = r"E:\summer-autumn-winter.tif" #b02-b03-b04-b08summer-autumn-winter E:\summer-autumn-winter-ndviChange.tif
image_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\RGB_B08_clipped_villa.tif"
shapefile_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\06_Field_Data_all\Portugal\VilaDeRei_UTM29N\VilaDeRei_Forest_UTM29N.shp"
mask_output_path = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\labels_mask-RGB_B08_vila.tif"

patch_size = 150

images_out_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\images-RGB_B08_vilaDeRei"
masks_out_dir = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\03_Forest_Fragm\Ergaleia\forestSegm_thasos-MultiSpectral-RGB+B08\Portugal_test\masks-RGB_B08_vilaDeRei"

os.makedirs(images_out_dir, exist_ok=True)
os.makedirs(masks_out_dir, exist_ok=True)

# -----------------------------
# 2️⃣ Load base raster (image)
# -----------------------------
with rasterio.open(image_path) as src:
    image_meta = src.meta.copy()
    crs = src.crs
    transform = src.transform
    height = src.height
    width = src.width
    image = src.read()  # (bands, H, W)

# -----------------------------
# 3️⃣ Load shapefile and rasterize mask
# -----------------------------
gdf = gpd.read_file(shapefile_path)

# Reproject if necessary
if gdf.crs != crs:
    gdf = gdf.to_crs(crs)

mask = features.rasterize(
    ((geom, value) for geom, value in zip(gdf.geometry, gdf["Land_Cover"])),
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype="uint8"
)

# mask = features.rasterize(
#     (
#         (geom, 1 if species > 0 else 0)
#         for geom, species in zip(gdf.geometry, gdf['"Species_N'])
#     ),
#     out_shape=(height, width),
#     transform=transform,
#     fill=0,
#     dtype=np.uint8,
# )

# -----------------------------
# 4️⃣ Save full-size mask GeoTIFF
# -----------------------------
mask_meta = image_meta.copy()
mask_meta.update({
    "count": 1,
    "dtype": "uint8"
})

with rasterio.open(mask_output_path, "w", **mask_meta) as dst:
    dst.write(mask, 1)

print(f"✅ Full mask saved at: {mask_output_path}")

# -----------------------------
# 5️⃣ Patchify and save patches as GeoTIFFs
# -----------------------------
n_rows = ceil(height / patch_size)
n_cols = ceil(width / patch_size)
count = 0
sti = 6 #for second dataset
stj = 5 #for second dataset

with rasterio.open(image_path) as src:
    for i in range(n_rows):
        for j in range(n_cols):
            row_off = i * patch_size
            col_off = j * patch_size

            win = Window(col_off=col_off, row_off=row_off, width=patch_size, height=patch_size)

            # Read image window and corresponding mask window
            img_patch = src.read(window=win)
            mask_patch = mask[row_off:row_off + patch_size, col_off:col_off + patch_size]

            # Skip if window extends outside image bounds
            if img_patch.shape[1] == 0 or img_patch.shape[2] == 0:
                continue

            # Compute transform for this patch
            patch_transform = src.window_transform(win)

            # Define metadata for patch
            img_meta = src.meta.copy()
            img_meta.update({
                "height": img_patch.shape[1],
                "width": img_patch.shape[2],
                "transform": patch_transform
            })

            mask_meta = mask_meta.copy()
            mask_meta.update({
                "height": mask_patch.shape[0],
                "width": mask_patch.shape[1],
                "transform": patch_transform
            })

            # Save patches as GeoTIFF
            img_name = os.path.join(images_out_dir, f"image_{sti+i}_{stj+j}.tif") #for second dataset
            mask_name = os.path.join(masks_out_dir, f"mask_{sti+i}_{stj+j}.tif") #for second dataset

            # img_name = os.path.join(images_out_dir, f"image_{i}_{j}.tif")
            # mask_name = os.path.join(masks_out_dir, f"mask_{i}_{j}.tif")

            with rasterio.open(img_name, "w", **img_meta) as dst:
                dst.write(img_patch)

            with rasterio.open(mask_name, "w", **mask_meta) as dst:
                dst.write(mask_patch, 1)

            count += 1

print(f"✅ Created {count} GeoTIFF patches.")
print(f"Images saved to → {images_out_dir}")
print(f"Masks saved to  → {masks_out_dir}")
