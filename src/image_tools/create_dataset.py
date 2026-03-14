"""
Convert resized images to numpy arrays and labels from XML annotations.
"""

import os
import glob
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
from PIL import Image


def parse_xml_annotations(xml_file: str | os.PathLike) -> Dict[str, int]:
    """Parse XML file and return {image_name: microaneurysm_count}."""
    tree = ET.parse(xml_file)
    root = tree.getroot()

    annotations: Dict[str, int] = {}

    for image in root.findall("annotations-per-image"):
        image_name = image.get("imagename")
        if not image_name:
            continue

        microaneurysm_count = 0
        for annotation in image.findall("annotation"):
            for mark in annotation.findall("mark"):
                if mark.get("x"):
                    microaneurysm_count += 1

        annotations[image_name] = microaneurysm_count

    return annotations


def create_binary_labels(
    image_names: List[str],
    annotations: Dict[str, int],
) -> np.ndarray:
    """Create binary labels: 1=microaneurysm present, 0=absent."""
    labels = [
        1 if annotations.get(name, 0) > 0 else 0
        for name in image_names
    ]
    return np.array(labels, dtype=np.uint8)


def load_images_as_arrays(
    image_paths: List[str],
    image_size: Tuple[int, int] = (512, 512),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load images as RGB arrays and split into channels.

    Assumes all images are the same size (image_size).
    """
    num_images = len(image_paths)
    h, w = image_size[1], image_size[0]

    rgb_array = np.zeros((num_images, h, w, 3), dtype=np.uint8)
    r_array = np.zeros((num_images, h, w), dtype=np.uint8)
    g_array = np.zeros((num_images, h, w), dtype=np.uint8)
    b_array = np.zeros((num_images, h, w), dtype=np.uint8)

    for image, img_path in enumerate(image_paths):
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img_array = np.array(img)
            rgb_array[image] = img_array
            r_array[image] = img_array[:, :, 0]
            g_array[image] = img_array[:, :, 1]
            b_array[image] = img_array[:, :, 2]

    return rgb_array, r_array, g_array, b_array
