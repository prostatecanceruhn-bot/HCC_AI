"""Evaluate slide composition with a five-class UNI checkpoint."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from .summary import write_report


def parser():
    cli = argparse.ArgumentParser(prog="python -m hcc.classify", description=__doc__)
    cli.add_argument("--slides", required=True, type=Path, help="TIFF directory or text list")
    cli.add_argument("--masks", required=True, type=Path, help="Segmentation results or flat ROI directory")
    cli.add_argument("--weights", required=True, type=Path, help="Five-class state dictionary")
    cli.add_argument("--mpp", required=True, type=float, help="Native target micrometres per pixel")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--references", type=Path, help="Native 20x SVS directory for histogram matching")
    cli.add_argument("--count", type=int, help="Reference sample size (80 with references, otherwise 0)")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--indexed", action="store_true", help="Use paletted PNGs to save memory")
    cli.add_argument("--resume", action="store_true", help="Reuse completed slides from this run")
    cli.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return cli


def targets(source):
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    else:
        paths = [Path(line.strip()) for line in source.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    result = {}
    for p in paths:
        if p.suffix.lower() == ".svs" or not p.exists():
            choices = [p.with_suffix(ext) for ext in (".tif", ".tiff", ".TIF", ".TIFF")]
            found = {q.resolve() for q in choices if q.is_file()}
            if len(found) != 1:
                raise ValueError(f"Expected exactly one matching TIFF for {p.name}")
            p = found.pop()
        if not p.is_file() or p.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(f"Invalid target TIFF: {p.name}")
        if p.stem.casefold() in result:
            raise ValueError(f"Duplicate slide stem: {p.stem}")
        result[p.stem.casefold()] = p
    if not result:
        raise ValueError("No target TIFFs found")
    return list(result.values())


def pairs(slides, masks):
    jobs = []
    used = set()
    for slide in targets(slides):
        choices = [masks / slide.stem / "mask_cropped.png",
                   masks / (slide.stem + ".png"), masks / (slide.stem + "_label.png")]
        found = [p for p in choices if p.is_file()]
        if len(found) != 1 or found[0].resolve() in used:
            raise ValueError(f"Expected one unique unpadded ROI for {slide.name}")
        jobs.append((slide, found[0]))
        used.add(found[0].resolve())
    return jobs


def plan(args):
    if not 0 < args.mpp <= 0.525:
        raise ValueError("Expected native MPP in (0, 0.525]")
    if not args.weights.is_file():
        raise ValueError("Missing five-class checkpoint")
    if args.count is None:
        args.count = 80 if args.references else 0
    if args.count < 0 or bool(args.count) != bool(args.references):
        raise ValueError("Supply --references with a positive count, or omit both")
    refs = []
    if args.references:
        options = sorted(p for p in args.references.iterdir()
                         if p.is_file() and p.suffix.lower() == ".svs")
        if len(options) < args.count:
            raise ValueError(f"Need {args.count} reference slides, found {len(options)}")
        refs = random.Random(args.seed).sample(options, args.count)
    jobs = pairs(args.slides, args.masks)
    files = [args.weights, *refs, *(p for pair in jobs for p in pair)]
    identities = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    signature = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
    config = dict(mpp=args.mpp, count=args.count, seed=args.seed, indexed=args.indexed,
                  device=args.device, inputs=signature)
    manifest = args.output / "run.json"
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != config:
            raise ValueError("Run settings or input files changed. Choose a new output directory.")
    elif args.output.exists():
        raise ValueError("Use a new output directory or --resume")
    return jobs, config, refs


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        jobs, config, refs = plan(args)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))

    import torch
    from .models import UNI, restore
    from .tiles import process_target_slide, reference_histograms_from_folder

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA unavailable")
    model = restore(UNI(num_classes=5), args.weights, device)
    out = args.output
    if not args.resume:
        out.mkdir(parents=True)
        (out / "run.json").write_text(json.dumps(config, indent=2))
    qc = out / "tissue_mask_QC"
    histogram = None
    if refs:
        qc.mkdir(exist_ok=True)
        histogram = reference_histograms_from_folder(refs, qc)
    report = out / "composition.xlsx"
    rows = []
    failures = []
    log = out / "failed_slides.txt"
    log.write_text("")
    for slide, mask in jobs:
        record = out / (slide.stem + ".counts.json")
        image = out / (slide.stem + "_label.png")
        if args.resume and record.exists() and image.exists():
            row = json.loads(record.read_text())
        else:
            try:
                row = process_target_slide(mask, slide, histogram, model, device, args, qc)
            except Exception as exc:
                message = f"{slide.name}\t{type(exc).__name__}: {exc}"
                print(message, flush=True)
                failures.append(message)
                log.write_text("\n".join(failures) + "\n")
                continue
            tmp = record.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(record)
        rows.append(row)
        write_report(rows, report)
    if failures:
        raise SystemExit(f"{len(failures)} slides failed. See {log}")
    print(f"Completed {len(rows)} slides. Results saved in {report}")


if __name__ == "__main__":
    main()
