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
