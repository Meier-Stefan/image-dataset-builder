import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from src.image_tools.add_test_images import (
    load_training_data,
    load_and_preprocess_test_images,
    create_synthetic_test_labels,
    flatten_and_normalize,
)


def cli(argv: list[str] | None = None) -> int:
    """CLI entrypoint for pyproject.toml console scripts."""
    try:
        parser = argparse.ArgumentParser(
            description="Combine training data with test images for VAE training."
        )
        parser.add_argument(
            "--base-dir", "-d",
            default="resized_images",
            help="Base directory containing training npz and test images.",
        )
        parser.add_argument(
            "--train-npz",
            default="retina_training_data.npz",
            help="Training data npz filename (default: retina_training_data.npz).",
        )
        parser.add_argument(
            "--test-glob",
            default="*_test.jpg",
            help="Glob pattern for test images (default: *_test.jpg).",
        )
        parser.add_argument(
            "--output",
            default="retina_vae_data.npz",
            help="Output npz filename (default: retina_vae_data.npz).",
        )
        parser.add_argument(
            "--image-size", "-s",
            type=lambda s: tuple(map(int, s.split(","))),
            default=(512, 512),
            help="Target image size as width,height (default: 512,512).",
        )
        
        args = parser.parse_args(argv)
        base_dir = Path(args.base_dir)
        
        print("Loading training data...")
        train_npz_path = base_dir / args.train_npz
        x_train_rgb, y_train = load_training_data(train_npz_path)
        
        print(f"Training images shape: {x_train_rgb.shape}")
        print(f"Training labels shape: {y_train.shape}")
        print(f"Training label distribution: {np.bincount(y_train)}")
        
        print("\nLoading test images...")
        test_image_paths = sorted(glob.glob(str(base_dir / args.test_glob)))
        if not test_image_paths:
            raise ValueError(f"No test images found matching '{args.test_glob}' in {base_dir}")
        
        print(f"Found {len(test_image_paths)} test images")
        x_test_rgb = load_and_preprocess_test_images(test_image_paths, args.image_size)
        print(f"Test images shape: {x_test_rgb.shape}")
        
        print("\nCreating synthetic test labels...")
        y_test = create_synthetic_test_labels(len(x_test_rgb))
        print(f"Test label distribution: {np.bincount(y_test)}")
        
        print("\nFlattening and normalizing...")
        x_train_flat = flatten_and_normalize(x_train_rgb)
        x_test_flat = flatten_and_normalize(x_test_rgb)
        
        print(f"Flattened x_train shape: {x_train_flat.shape}")
        print(f"Flattened x_test shape: {x_test_flat.shape}")
        
        output_path = base_dir / args.output
        np.savez_compressed(
            output_path,
            x_train=x_train_flat,
            x_test=x_test_flat,
            y_train=y_train,
            y_test=y_test,
        )
        print(f"\nSaved to: {output_path}")
        
        print("\nVerification:")
        with np.load(output_path) as data:
            print(f"Keys: {list(data.keys())}")
            for key in data.keys():
                print(f"  {key}: {data[key].shape}")
        
        expected_pixels = args.image_size[0] * args.image_size[1] * 3
        print(f"\nInput dimension check: {x_train_flat.shape[1]} (expected {expected_pixels})")
        print(f"Match: {x_train_flat.shape[1] == expected_pixels}")
        
        return 0
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
