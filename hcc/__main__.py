"""Command-line interface for HCC segmentation."""
import argparse
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in [
        ("prepare", "Create registered maps from whole-slide images"),
        ("predict", "Segment prepared slide folders"),
        ("run", "Prepare slides and segment them"),
    ]:
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("--input", type=Path, required=True, help="Input directory")
        cmd.add_argument("--output", type=Path, required=True, help="New output directory")
        cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if name != "predict":
            cmd.add_argument("--aux", type=Path, required=True, help="Full UNI classifier checkpoint")
            cmd.add_argument("--level", type=int, help="RGB pyramid level (default: automatic)")
        if name != "prepare":
            cmd.add_argument("--seg", type=Path, required=True, help="Gated U-Net checkpoint")
            cmd.add_argument("--threshold", type=float, default=0.5)
    return root


def validate(args):
    if not args.input.is_dir():
        raise ValueError("Input directory does not exist")
    if args.output.exists():
        raise ValueError("Choose a new output directory to avoid overwriting previous results")
    if not 0 < getattr(args, "threshold", 0.5) < 1:
        raise ValueError("Threshold must be between 0 and 1, exclusive")
    for name in ("aux", "seg"):
        if hasattr(args, name) and not getattr(args, name).is_file():
            raise ValueError(f"Missing --{name} checkpoint")
    items = {}
    for path in sorted(args.input.iterdir()):
        if path.name.startswith("."):
            continue
        if args.command == "predict":
            if not path.is_dir():
                continue
            key = path.name
            for kind in ("rgb", "edge", "intensity", "auxiliary"):
                if not (path / f"{kind}.png").is_file():
                    raise ValueError(f"Missing {kind}.png in {path}")
        else:
            if not path.is_file() or path.suffix.lower() not in {".svs", ".tif", ".tiff", ".ndpi"}:
                continue
            key = path.stem
        if key.casefold() in items:
            raise ValueError(f"Duplicate slide identifier: {key}")
        items[key.casefold()] = (key, path)
    if not items:
        raise ValueError("No supported inputs found")
    return list(items.values())


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        items = validate(args)
    except ValueError as error:
        cli.error(str(error))

    import torch
    from .models import load_model
    from .pipeline import predict, prepare

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA unavailable. Use --device cpu.")
    args.output.mkdir(parents=True)
    if args.command != "predict":
        auxiliary = load_model(args.aux, device, auxiliary=True)
        prepared = []
        for key, source in items:
            print(f"Preparing {key}", flush=True)
            folder = args.output / key
            folder.mkdir()
            prepare(source, folder, auxiliary, device, args.level)
            prepared.append((key, folder))
        del auxiliary
        items = prepared
    if args.command != "prepare":
        model = load_model(args.seg, device)
        for key, folder in items:
            print(f"Segmenting {key}", flush=True)
            target = args.output / key
            if args.command == "predict":
                target.mkdir()
            predict(folder, target, model, device, args.threshold)


if __name__ == "__main__":
    main()
