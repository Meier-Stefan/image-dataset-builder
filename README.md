# Image Dataset Builder

A tool to create numpy array datasets from images.

Currently contains code to handle the [Retina Online Challenge](https://webeye.ophth.uiowa.edu/ROC/) dataset. It only counts annotations with marks as annotations. 

Warning: Do not actually use this tool as is for something serious, it is part of a preliminary experiment that did not use labels, test labels are randomly generated, just to prepare the dataset for another project that needed them present, but was not using them.

## Installation

### Prerequisites

This project uses UV to create the environment. `pip` can be used, but docs for `uv` are provided.

### Create environment

```bash
uv sync
```

### Activate environment and make cli scripts available

```bash
source .venv/bin/activate
```

## CLI Commands

This is a very specific package and can be modified for creating datasets out of other images. But for the ROC dataset, the cli scripts should be followed in this order, because I realised only after creating the training dataset, that the testing one does not have annotations, so it produces random ones before adding the test images.

All the cli commands can be run with the `-h` or `--help` flag to get full info about functionality.

### 1. resize-images

Resize all images in a directory:

Run this for the test and the train images.

```bash
resize-images --input /path/to/images --output resized_images --size 512,512
```

### create-dataset

Build a numpy dataset from resized images and XML annotations:

```bash
create-dataset --images-dir resized_images --xml annotations-consensus-ma-only.xml --output dataset.npz
```

### add-test-images

Put the dataset with the trainingdata into the folder with the resized test images and run the command to add. It is designed like this on purpose.

#### Custom paths

```bash
add-test-images --base-dir resized_images --train-npz dataset.npz
```


#### What the Script Does (Step by Step)

This script combines training and test images into a single NPZ file compatible with the VAE training pipeline.

1. Load Training Data
- Loads the existing `dataset.npz` file
- Extracts `x_train_rgb` (RGB images, shape: 50×512×512×3)
- Extracts `y_train` (labels, shape: 50,)

2. Load and Resize Test Images
- Finds all `*_test.jpg` images in the current directory (50 images)
- Resizes each image to 512×512 pixels (matching training data dimensions)
- Handles RGBA/LA image modes by converting to RGB
- Stores images as numpy array (shape: 50×512×512×3)

3. Flatten Images
- Reshapes images from (n, 512, 512, 3) to (n, 786432)
- Normalizes pixel values to [0, 1] range (divides by 255)
- `786432 = 512 × 512 × 3`

4. Create Test Labels
- Since test images have no annotations, creates dummy labels
- 25 zeros (no microaneurysm) and 25 ones (microaneurysm present)
- Labels are shuffled randomly

5. Save NPZ File
- Saves to `retina_vae_data.npz` with keys:
  - `x_train`: Training images (50, 786432)
  - `x_test`: Test images (50, 786432)
  - `y_train`: Training labels (50,)
  - `y_test`: Test labels (50,)

##### Output

```
retina_vae_data.npz
├── x_train: (50, 786432) - float32, normalized [0,1]
├── x_test:  (50, 786432) - float32, normalized [0,1]
├── y_train: (50,)        - uint8, 0 or 1
└── y_test:  (50,)        - uint8, 0 or 1 (dummy labels)
```

