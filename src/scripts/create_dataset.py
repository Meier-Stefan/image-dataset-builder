import argparse
import glob
import os
from pathlib import Path
import sys

import numpy as np

from src.image_tools.create_dataset import (
    create_binary_labels,
    load_images_as_arrays,
    parse_xml_annotations,
)


def cli(argv: list[str] | None = None) -> int:
    """CLI entrypoint for pyproject.toml console scripts."""
    try:
        parser = argparse.ArgumentParser(
            description="Build retina training npz from resized images and XML annotations."
        )
        parser.add_argument(
            "--images-dir", "-i",
            default="resized_images",
            help="Directory with resized images (default: resized_images).",
        )
        parser.add_argument(
            "--xml",
            default="annotations-consensus-ma-only.xml",
            help="Path to XML annotations (default: annotations-consensus-ma-only.xml).",
        )
        parser.add_argument(
            "--output",
            default="retina_training_data.npz",
            help="Output npz filename (default: retina_training_data.npz in images-dir).",
        )
        parser.add_argument(
            "--image-size",
            "-s",
            type=int,
            default=512,
            help="Image size (default: 512, creates square images).",
        )

        args = parser.parse_args()

        annotations = parse_xml_annotations(args.xml)

        images_dir = Path(args.images_dir)
        image_paths = sorted(glob.glob(str(images_dir / "*.jpg")))
        image_names = [os.path.basename(p) for p in image_paths]

        print(f"Found {len(image_paths)} images")
        num_pos = sum(1 for n in image_names if annotations.get(n, 0) > 0)
        print(f"Images with annotations: {num_pos}")
        print(f"Images without annotations: {len(image_names) - num_pos}")

        labels = create_binary_labels(image_names, annotations)

        print("Loading images...")
        image_size = (args.image_size, args.image_size)
        rgb_array, r_array, g_array, b_array = load_images_as_arrays(image_paths, image_size)

        output_file = images_dir / args.output
        np.savez_compressed(
            output_file,
            x_train_rgb=rgb_array,
            x_train_r=r_array,
            x_train_g=g_array,
            x_train_b=b_array,
            y_train=labels,
            image_names=np.array(image_names),
        )

        print(f"Saved to: {output_file}")
        print("\nVerification:")
        print(f"x_train_rgb shape: {rgb_array.shape}")
        print(f"x_train_r shape: {r_array.shape}")
        print(f"x_train_g shape: {g_array.shape}")
        print(f"x_train_b shape: {b_array.shape}")
        print(f"y_train shape: {labels.shape}")
        print(f"Label distribution: {np.bincount(labels)}")
        print(
            f"Data types: RGB={rgb_array.dtype}, Labels={labels.dtype}"
        )
        return 0
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
