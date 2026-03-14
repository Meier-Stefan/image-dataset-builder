"""
Create VAE-compatible dataset by combining training data with test images.
Flattens and normalizes images to [0,1] range with binary labels.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_training_data(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load training RGB images and labels from existing npz file."""
    data = np.load(npz_path)
    x_train_rgb = data["x_train_rgb"]
    y_train = data["y_train"]
    data.close()
    return x_train_rgb, y_train


def load_and_preprocess_test_images(
    test_image_paths: list[str],
    target_size: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Load test images, resize to target_size, and return RGB arrays."""
    test_images = []
    
    for img_path in test_image_paths:
        with Image.open(img_path) as img:
            # Convert RGBA/LA to RGB
            if img.mode in ("RGBA", "LA"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1])
                img = background
            
            # Resize
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            img_array = np.array(img, dtype=np.uint8)
            test_images.append(img_array)
    
    return np.array(test_images, dtype=np.uint8)


def create_synthetic_test_labels(num_test: int) -> np.ndarray:
    """Create balanced synthetic labels for test set (roughly 50/50)."""
    num_neg = num_test // 2
    num_pos = num_test - num_neg
    y_test = np.array([0] * num_neg + [1] * num_pos, dtype=np.uint8)
    
    # Shuffle for randomness (fixed seed for reproducibility)
    rng = np.random.default_rng(42)
    rng.shuffle(y_test)
    
    return y_test


def flatten_and_normalize(
    x_rgb: np.ndarray, dtype=np.float32
) -> np.ndarray:
    """Flatten images from (N,H,W,C) to (N, H*W*C) and normalize to [0,1]."""
    return x_rgb.reshape(len(x_rgb), -1).astype(dtype) / 255.0


