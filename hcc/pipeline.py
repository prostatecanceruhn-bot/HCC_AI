"""Prepare registered inputs, infer tumour bed and remove canvas padding."""
import json

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

from .geometry import Frame, PATCH, SIZE

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalized(rgb):
    return normalize(to_tensor(rgb), MEAN, STD)


def canvas(array, frame, fill):
    left, top, w, h = frame.box
    result = np.full((SIZE, SIZE) + array.shape[2:], fill, dtype=np.uint8)
    result[top:top+h, left:left+w] = cv2.resize(
        array, (w, h), interpolation=cv2.INTER_NEAREST
    )
    return result


def write_maps(rgb, folder):
    """Use PNG decoding for Canny, matching the original grayscale reader."""
    path = folder / "rgb.png"
    Image.fromarray(rgb).save(path)
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    Image.fromarray(cv2.Canny(gray, 100, 200)).save(folder / "edge.png")
    intensity = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    Image.fromarray(intensity).save(folder / "intensity.png")


@torch.inference_mode()
def auxiliary_mask(slide, frame, model, device):
    """Store one label per tile instead of allocating a level-zero mask."""
    grid = np.zeros((frame.height // PATCH + 1, frame.width // PATCH + 1), np.uint8)
    for x, y in frame.patches():
        patch = np.asarray(slide.read_region((x, y), 0, (PATCH, PATCH)).convert("RGB"))
        if patch.mean() >= 235 or patch.std() <= 3.6:
            continue
        scores = model(normalized(patch).unsqueeze(0).to(device))
        if scores.argmax(dim=1).item() in (5, 6, 7):
            grid[y // PATCH, x // PATCH] = 255
    _, _, w, h = frame.box
    rows = np.arange(h) * frame.height // h // PATCH
    cols = np.arange(w) * frame.width // w // PATCH
    return canvas(grid[np.ix_(rows, cols)], frame, 0)


def prepare(path, folder, model, device, level):
    import openslide

    with openslide.OpenSlide(str(path)) as slide:
        frame = Frame(*slide.dimensions)
        if level is None:
            level = slide.get_best_level_for_downsample(max(1, max(slide.dimensions) / SIZE))
        if not 0 <= level < slide.level_count:
            raise ValueError(f"Invalid pyramid level {level} for {path.name}")
        dims = slide.level_dimensions[level]
        if dims[0] * dims[1] > 100_000_000:
            raise ValueError("RGB level too large. Select a coarser level or supply prepared inputs.")
        rgb = slide.read_region((0, 0), level, dims).convert("RGB")
        write_maps(canvas(np.asarray(rgb), frame, 255), folder)
        mask = auxiliary_mask(slide, frame, model, device)
        Image.fromarray(mask).save(folder / "auxiliary.png")
        metadata = dict(width=frame.width, height=frame.height, rgb_level=level)
        (folder / "geometry.json").write_text(json.dumps(metadata, indent=2) + "\n")


def read_map(folder, name, mode="RGB"):
    with Image.open(folder / (name + ".png")) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError(f"{folder}/{name}.png must be {SIZE} x {SIZE}")
        return np.array(image.convert(mode))


def inputs(folder):
    """Return CHW tensors for RGB + edge + intensity (5) and RGB + auxiliary (4)."""
    rgb = normalized(read_map(folder, "rgb"))
    intensity = to_tensor(read_map(folder, "intensity", mode="L"))

    def single(name):
        return to_tensor(read_map(folder, name)).mean(0, keepdim=True)

    return torch.cat((rgb, single("edge"), intensity)), torch.cat((rgb, single("auxiliary")))


@torch.inference_mode()
def predict(folder, target, model, device, threshold):
    first, second = inputs(folder)
    probs, _ = model(first[None].to(device), second[None].to(device))
    if not torch.isfinite(probs).all():
        raise ValueError("Non-finite segmentation probabilities")
    mask = (probs[0, 0] > threshold).byte().cpu().numpy() * 255
    Image.fromarray(mask).save(target / "mask.png")
    metadata = folder / "geometry.json"
    if metadata.exists():
        dims = json.loads(metadata.read_text())
        x, y, w, h = Frame(dims["width"], dims["height"]).box
        Image.fromarray(mask[y:y+h, x:x+w]).save(target / "mask_cropped.png")
