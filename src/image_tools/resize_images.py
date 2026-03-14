"""
Resize images to a fixed size.
"""
import os
from pathlib import Path
from typing import Tuple
from PIL import Image


SUPPORTED_FORMATS = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')


def resize_images(
    input_dir: str | os.PathLike,
    target_size: Tuple[int, int] = (512, 512),
    output_dir: str | os.PathLike = "resized_images",
) -> int:
    """Resize all images in input_dir to target_size and save them in output_dir.

    Returns the number of resized images.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    resized_count = 0

    for path in input_dir.iterdir():
        if not path.is_file() or not path.suffix.lower() in SUPPORTED_FORMATS:
            continue

        out_path = output_dir / path.name

        try:
            with Image.open(path) as img:
                if img.mode in ("RGBA", "LA"):
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[-1])
                    img = background

                resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
                resized_img.save(out_path, quality=95)
                resized_count += 1
                print(f"Resized {path.name} to {target_size}")
        except Exception as e:
            print(f"Error processing {path.name}: {e}")

    print(f"\nSuccessfully resized {resized_count} images to {target_size}")
    return resized_count
