"""Convert a white-background annotation to a binary mask at its original size."""
import argparse
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    import numpy as np
    from PIL import Image

    with Image.open(args.source) as image:
        foreground = np.any(np.asarray(image.convert("RGB")) != 255, axis=-1)
    with args.target.open("xb") as stream:
        Image.fromarray(foreground.astype(np.uint8) * 255).save(stream, format="PNG")


if __name__ == "__main__":
    main()
