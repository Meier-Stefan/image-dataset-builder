import argparse
import sys

from src.image_tools.resize_images import resize_images


def parse_size(size_str: str) -> tuple[int, int]:
    try:
        w, h = map(int, size_str.split(","))
        return w, h
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Size must be in format width,height (e.g., 512,512)"
        )


def cli(argv: list[str] | None = None) -> int:
    """CLI entrypoint for pyproject.toml console scripts."""
    try:
        parser = argparse.ArgumentParser(description="Resize all images in a directory.")
        parser.add_argument(
            "--input", "-i",
            default=".",
            help="Input directory (default: current).",
        )
        parser.add_argument(
            "--output", "-o",
            default="resized_images",
            help="Output directory (default: resized_images).",
        )
        parser.add_argument(
            "--size", "-s",
            type=parse_size,
            default=(512, 512),
            help="Target size as width,height (default: 512,512).",
        )

        args = parser.parse_args(argv)
        resize_images(args.input, args.size, args.output)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
