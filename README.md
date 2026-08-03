# ForestCover_segmentation
# Methodology

## 1. Training Data

The workflow begins by converting manually digitized reference polygons into a **pixel-aligned label raster**, ensuring that every pixel in the satellite imagery has a corresponding class label.

The labelled raster and the multi-band composite image are then divided into **fixed-size training tiles**.

| Parameter | Value |
|-----------|-------|
| Training tile size | **150 × 150 px** (configurable) |
| Output format | Paired GeoTIFF image + label tiles |

During preprocessing:

- Image and label tiles are generated as matching pairs.
- Tiles containing **no labelled pixels** are discarded.
- Tiles consisting entirely of **NoData pixels** are removed.
- The remaining tiles form the training dataset.

### Prediction Tiling

Inference uses a different strategy to minimize edge artifacts.

| Parameter | Value |
|-----------|-------|
| Prediction tile size | **512 × 512 px** |
| Tile overlap | **50%** |
| Blending | Gaussian spatial weighting |

The overlapping predictions are blended together using Gaussian weighting, producing seamless classification across tile boundaries.

---

## 2. Model Architecture and Training

The workflow uses a **U-Net** semantic segmentation architecture with a **ResNet-50** encoder.

Because the multispectral imagery does not match standard RGB ImageNet inputs, the encoder is **trained from scratch** using random initialization rather than pretrained ImageNet weights.

The same architecture is used for both workflows:

- Binary forest-cover classification
- Multi-class species classification

The only differences are:

- Number of output channels
- Loss function
- Evaluation metrics

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net |
| Encoder | ResNet-50 |
| Optimizer | Adam |
| Weight decay | 1 × 10⁻⁵ |
| Initial learning rate | 1 × 10⁻⁴ |
| LR scheduler | Reduce by 50% after 4 epochs without validation improvement |
| Epochs | 40 |
| Batch size | 4 |
| Train / Validation split | 80% / 20% |

### Loss Functions

| Configuration | Loss |
|--------------|------|
| Forest cover | Dice Loss + Binary Cross Entropy |
| Species classification | Dice Loss + Categorical Cross Entropy |

### Data Preprocessing

Before training:

- Empty label patches are removed.
- NoData image patches are discarded.
- Images are resized to a common working resolution.
- Pixel values are converted from raw digital numbers to a standardized reflectance range.

### Data Augmentation

To improve generalization, random augmentations are applied during training:

- Horizontal flips
- Vertical flips
- 90° rotations
- Brightness jitter
- Contrast jitter

Validation images are **not augmented** beyond resizing.

### Training Monitoring

During every epoch, the workflow records:

- Training loss
- Validation loss
- Training IoU
- Validation IoU

The trained model weights are saved for future inference without retraining.

---

## 2.a Model Optimisation and Training Schedule

Training uses the **Adam** optimizer with L2 weight decay.

### Learning Rate Schedule

- Initial learning rate: **1 × 10⁻⁴**
- Reduced by **50%**
- Triggered after **4 consecutive epochs** without validation loss improvement

### Training Parameters

| Parameter | Value |
|-----------|-------|
| Epochs | 40 |
| Batch size | 4 |
| Optimizer | Adam |
| Weight decay | 1 × 10⁻⁵ |

This adaptive schedule allows rapid convergence during early training while enabling finer optimization later in the training process.

---

## 2.b Evaluation Metrics

Model performance is evaluated after every epoch using the held-out validation dataset.

### Intersection over Union (IoU)

The primary segmentation metric measuring overlap between predicted and reference pixels.

- Range: **0–1**
- Higher is better
- Penalizes both false positives and false negatives

For multi-class classification:

- Per-class IoU
- Mean IoU (mIoU)

are both reported.

### F1 Score

The harmonic mean of:

- Precision
- Recall

Reported as:

- Binary F1 (forest cover)
- Macro-averaged F1 (species classification)

### Pixel Accuracy

Overall percentage of correctly classified pixels.

Although reported, pixel accuracy is **not** the primary model-selection metric because it can be misleading for highly imbalanced datasets.

### Precision and Recall

For binary forest-cover classification:

- Precision indicates false-positive tendency.
- Recall indicates false-negative tendency.

These metrics help distinguish between over-prediction and under-prediction of forest cover.

### Training and Validation Loss

Loss is recorded throughout training to monitor:

- Convergence
- Overfitting
- Underfitting

A persistent divergence between training and validation loss indicates overfitting.

### Model Checkpoints

Two model checkpoints are saved:

- **Best validation model**
  - Highest IoU (forest cover)
  - Highest mIoU (species)

- **Final epoch model**

This allows deployment of either the best-performing or most recently trained model.

---

# Outputs

The primary output is a **full-scene classified raster** where every pixel receives a predicted class label.

## Forest Cover Output

| Class | Meaning |
|------|---------|
| 0 | Non-forest |
| 1 | Forest |

## Species Classification Output

Each pixel is assigned its corresponding species or forest-type code.

During training, internal contiguous class IDs are used for efficiency. These are automatically converted back to the original class codes before the final raster is written.

---

## Prediction Blending

Inference tiles overlap by **50%** and are merged using **Gaussian spatial weighting**, producing seamless predictions without visible tile boundaries.

---

## Generated Outputs

The workflow produces:

- Classified raster (GeoTIFF)
- Best-validation model weights
- Final model weights
- Training loss curves
- Validation loss curves
- Per-epoch IoU/mIoU
- F1 scores
- Pixel accuracy
- Precision and recall (binary configuration)

These outputs provide both the final classification products and a complete record of model performance for each pilot area.

