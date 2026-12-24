"""Tile-based TIFF inference and optional tissue-only histogram matching."""
import math
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image

from .summary import summarize
from .pipeline import normalized

PATCH_SIZE = 224
STRIDE = 224
MIN_ROI_FRACTION = 0.05
TARGET_MPP = 0.50         # Desired ~20x output grid.
THUMBNAIL_SIZE = 4096    # Tissue mask only. Never used for pixel histogram.
HIST_TILE_SIZE = 512     # Counts ALL tissue pixels at full 20x in small tiles.

TISSUE_S_MIN = 18
TISSUE_V_DARK = 225
TISSUE_V_MAX = 250
MIN_COMPONENT_AREA = 64


class TiffSlide:
    def __init__(self, path, mpp_x, mpp_y=None):
        self.path = Path(path)
        self._tif = tifffile.TiffFile(str(self.path))
        self._stores = {}
        self._arrays = {}
        try:
            self._series = self._tif.series[0]
            self._levels = self._series.levels
        except Exception:
            self.close()
            raise

        if mpp_y is None:
            mpp_y = mpp_x
        if not (np.isfinite(mpp_x) and np.isfinite(mpp_y) and mpp_x > 0 and mpp_y > 0):
            self.close()
            raise ValueError("Slide MPP must be positive and finite")
        self.properties = {
            "mpp-x": str(mpp_x),
            "mpp-y": str(mpp_y),
        }

        # Fail fast on unsupported TIFF image layout rather than silently
        # guessing channel axes or interpreting a stack as RGB.
        for level in self._levels:
            axes = level.axes
            if axes not in ("YXS", "YXC", "CYX", "SYX", "YX"):
                self.close()
                raise ValueError(f"Unsupported TIFF axes {axes!r}: {self.path}")
            if axes in ("YXS", "YXC") and level.shape[2] not in (3, 4):
                self.close()
                raise ValueError(f"Expected RGB/RGBA TIFF, got shape {level.shape}")
            if axes in ("CYX", "SYX") and level.shape[0] not in (3, 4):
                self.close()
                raise ValueError(f"Expected RGB/RGBA TIFF, got shape {level.shape}")

        self.dimensions = self._level_size(0)

    def _level_size(self, level):
        info = self._levels[level]
        return int(info.shape[info.axes.index("X")]), int(info.shape[info.axes.index("Y")])

    def _array(self, level):
        if level not in self._arrays:
            try:
                import zarr
            except ImportError as exc:
                raise ImportError(
                    "TIFF requires zarr for memory-efficient tile reads. "
                    "Install with: pip install zarr imagecodecs"
                ) from exc
            store = self._tif.aszarr(series=0, level=level)
            self._stores[level] = store
            self._arrays[level] = zarr.open(store, mode="r")
        return self._arrays[level]

    def _read_rgb(self, level, left, top, right, bottom, step_x=1, step_y=1):
        """Read an RGB rectangular region lazily; support RGB channel-first TIFFs."""
        axes = self._levels[level].axes
        selectors = tuple(
            slice(top, bottom, step_y) if axis == "Y" else
            slice(left, right, step_x) if axis == "X" else
            slice(None)
            for axis in axes
        )
        data = np.asarray(self._array(level)[selectors])
        if axes in ("CYX", "SYX"):
            data = np.moveaxis(data, 0, -1)
        elif axes == "YX":
            data = np.repeat(data[:, :, None], 3, axis=2)

        if data.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 TIFF, got {data.dtype}. "
                "Check TIFF bit depth before processing."
            )
        if data.shape[2] == 4:
            rgba = Image.fromarray(data, mode="RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(white, rgba).convert("RGB")
        return Image.fromarray(data, mode="RGB")

    def read_region(self, location, level, size):
        """Read a Level-0 rectangle using (x, y), (width, height)."""
        if level != 0:
            raise NotImplementedError("Only level=0 reads are needed here")
        left, top = map(int, location)
        width, height = map(int, size)
        max_width, max_height = self.dimensions
        if (left < 0 or top < 0 or width <= 0 or height <= 0 or
                left + width > max_width or top + height > max_height):
            raise ValueError("Requested TIFF region is outside image bounds")
        return self._read_rgb(0, left, top, left + width, top + height)

    def get_thumbnail(self, size):
        """Generate a whole-slide overview without loading full native TIFF."""
        requested_width, requested_height = map(int, size)
        width0, height0 = self.dimensions
        scale = min(requested_width / width0, requested_height / height0, 1.0)
        target_width = max(1, int(round(width0 * scale)))
        target_height = max(1, int(round(height0 * scale)))

        # For pyramidal TIFFs, prefer the coarsest level not smaller than
        # thumbnail resolution. For single-level TIFFs, stride-sample lazily.
        choice = 0
        for i in range(len(self._levels)):
            w, h = self._level_size(i)
            if w >= target_width and h >= target_height:
                choice = i
        level_width, level_height = self._level_size(choice)
        step_x = max(1, int(math.ceil(level_width / target_width)))
        step_y = max(1, int(math.ceil(level_height / target_height)))
        thumb = self._read_rgb(
            choice, 0, 0, level_width, level_height, step_x, step_y
        )
        if thumb.size != (target_width, target_height):
            thumb = thumb.resize((target_width, target_height), Image.Resampling.BICUBIC)
        return thumb

    def close(self):
        self._arrays.clear()
        for store in self._stores.values():
            close = getattr(store, "close", None)
            if close is not None:
                close()
        self._stores.clear()
        self._tif.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def get_20x_geometry(slide, target_mpp=TARGET_MPP):
    """(width20, height20, level0_pixels_per_20x_x, level0_pixels_per_20x_y)."""
    mx = slide.properties.get("mpp-x")
    my = slide.properties.get("mpp-y")
    if mx is None or my is None:
        raise ValueError("Missing configured slide MPP")
    mx, my = float(mx), float(my)
    if not (np.isfinite(mx) and np.isfinite(my) and mx > 0 and my > 0):
        raise ValueError(f"Invalid MPP values: {mx}, {my}")
    if mx > 1.05 * target_mpp or my > 1.05 * target_mpp:
        raise ValueError(f"Native resolution is coarser than 20x: MPP=({mx}, {my})")
    sx, sy = target_mpp / mx, target_mpp / my
    width0, height0 = slide.dimensions
    width20, height20 = round(width0 / sx), round(height0 / sy)
    if width20 <= 0 or height20 <= 0:
        raise ValueError("Invalid target 20x dimensions")
    return int(width20), int(height20), sx, sy


def get_reference_native_20x_geometry(slide):
    """Reference level 0 is expected to be native ~20x."""
    # OpenSlide metadata keys for SVS references.
    mx = slide.properties.get("openslide.mpp-x")
    my = slide.properties.get("openslide.mpp-y")
    if mx is not None and my is not None:
        mx, my = float(mx), float(my)
        if not (0.4 <= mx <= 0.6 and 0.4 <= my <= 0.6):
            raise ValueError(f"Reference is not native ~20x: MPP=({mx}, {my})")
    else:
        print("  WARNING: reference MPP missing; assuming native ~20x as in original script.", flush=True)
    width0, height0 = slide.dimensions
    return width0, height0, 1.0, 1.0


def generate_tissue_mask(slide, thumbnail_size=THUMBNAIL_SIZE):
    """Return (RGB thumbnail, L-mode tissue mask with 0/255 values)."""
    rgba = slide.get_thumbnail((thumbnail_size, thumbnail_size)).convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    thumbnail = Image.alpha_composite(canvas, rgba).convert("RGB")

    hsv = cv2.cvtColor(np.asarray(thumbnail), cv2.COLOR_RGB2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    tissue = (
        ((saturation > TISSUE_S_MIN) & (value < TISSUE_V_MAX))
        | (value < TISSUE_V_DARK)
    ) & (value > 20)
    tissue = tissue.astype(np.uint8)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(tissue, connectivity=8)
    cleaned = np.zeros_like(tissue)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA:
            cleaned[labels == index] = 255
    if not np.any(cleaned):
        raise ValueError("Empty thumbnail tissue mask: check stain thresholds")
    return thumbnail, Image.fromarray(cleaned, mode="L")


def mask_for_block(mask_thumbnail, x, y, pw, ph, full_w, full_h, threshold=0):
    """Project a full-field-of-view thumbnail/ROI mask onto a 20x block."""
    mw, mh = mask_thumbnail.size
    left = max(0, min(round(x * mw / full_w), mw - 1))
    top = max(0, min(round(y * mh / full_h), mh - 1))
    right = max(left + 1, min(round((x + pw) * mw / full_w), mw))
    bottom = max(top + 1, min(round((y + ph) * mh / full_h), mh))
    crop = mask_thumbnail.crop((left, top, right, bottom))
    if crop.size != (pw, ph):
        crop = crop.resize((pw, ph), Image.Resampling.NEAREST)
    return np.asarray(crop) > threshold


def read_20x_block(slide, x, y, pw, ph, sx, sy):
    """Read Level 0 at physical 20x output coordinates and resample to (pw, ph)."""
    x0, y0 = round(x * sx), round(y * sy)
    x1 = min(round((x + pw) * sx), slide.dimensions[0])
    y1 = min(round((y + ph) * sy), slide.dimensions[1])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Bad Level 0 region: ({x0}, {y0}) to ({x1}, {y1})")
    region = slide.read_region((int(x0), int(y0)), 0, (int(x1 - x0), int(y1 - y0)))
    rgba = region.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(canvas, rgba).convert("RGB")
    if rgb.size != (pw, ph):
        rgb = rgb.resize((pw, ph), Image.Resampling.BILINEAR)
    return np.asarray(rgb)


def tissue_histograms_full_20x(slide, tissue_mask, geometry, tile_size=HIST_TILE_SIZE):
    """Count ALL 20x tissue RGB pixels, not thumbnail RGB pixels."""
    width, height, sx, sy = geometry
    histogram = np.zeros((3, 256), dtype=np.int64)
    count = 0
    for y in range(0, height, tile_size):
        ph = min(tile_size, height - y)
        for x in range(0, width, tile_size):
            pw = min(tile_size, width - x)
            selected = mask_for_block(tissue_mask, x, y, pw, ph, width, height)
            if not selected.any():
                continue
            block = read_20x_block(slide, x, y, pw, ph, sx, sy)
            pixels = block[selected]
            count += len(pixels)
            for channel in range(3):
                histogram[channel] += np.bincount(pixels[:, channel], minlength=256)
    if count == 0:
        raise ValueError("No full-resolution 20x tissue pixels were selected")
    print(f"  Full-20x tissue pixels counted: {count:,}")
    return histogram


def matching_lookup(source_histograms, reference_histograms):
    """Exact empirical-CDF per-channel np.interp method."""
    lookup = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
    for channel in range(3):
        source_values = np.flatnonzero(source_histograms[channel])
        reference_values = np.flatnonzero(reference_histograms[channel])
        if not len(reference_values):
            raise ValueError("Reference tissue histogram is empty")
        if not len(source_values):
            continue
        source_cdf = np.cumsum(source_histograms[channel, source_values], dtype=np.float64)
        source_cdf /= source_cdf[-1]
        reference_cdf = np.cumsum(reference_histograms[channel, reference_values], dtype=np.float64)
        reference_cdf /= reference_cdf[-1]
        lookup[channel, source_values] = np.interp(
            source_cdf, reference_cdf, reference_values
        ).astype(np.uint8)
    return lookup


def match_tissue_patch(patch, mask, lookup):
    """Apply the LUT only to tissue pixels."""
    matched = patch.copy()
    selected = mask != 0
    for channel in range(3):
        matched[:, :, channel][selected] = lookup[
            channel, patch[:, :, channel][selected]
        ]
    return matched


# ============================================================================
# ============================================================================
def is_valid_patch(img_tile):
    return np.mean(img_tile) < 235 and np.std(img_tile) > 3.6


def save_color_mask(class_image, output_path, indexed):
    """Preserve five visible class colors. Indexed mode saves considerable RAM."""
    palette = [0] * (256 * 3)
    colors = {
        0: (0, 0, 0),      # background / unclassified
        1: (255, 0, 0),    # class 0 = viable, red
        2: (0, 255, 0),    # class 1 = fibrosis, green
        3: (255, 255, 0),  # class 2 = necrosis, yellow
        4: (255, 0, 255),  # class 3 = hemorrhage, magenta
        5: (255, 165, 0),  # class 4 = dying tumor, orange
    }
    for label, rgb in colors.items():
        palette[3 * label:3 * label + 3] = rgb
    image = Image.fromarray(class_image, mode="P")
    image.putpalette(palette)
    if not indexed:
        image = image.convert("RGB")
    image.save(output_path)


def reference_histograms_from_folder(selected, qc):
    # Lazy import: no OpenSlide installation needed when matching is disabled.
    import openslide

    (qc / "sampled_reference_slides.txt").write_text(
        "\n".join(p.name for p in selected) + "\n", encoding="utf-8"
    )
    histogram = np.zeros((3, 256), dtype=np.int64)
    for i, path in enumerate(selected, 1):
        print(f"Reference {i}/{len(selected)}: {path.name}", flush=True)
        with openslide.OpenSlide(str(path)) as slide:
            geometry = get_reference_native_20x_geometry(slide)
            thumbnail, tissue_mask = generate_tissue_mask(slide)
            thumbnail.save(qc / f"reference_{i:02d}_thumbnail.png")
            tissue_mask.save(qc / f"reference_{i:02d}_tissue_mask.png")
            histogram += tissue_histograms_full_20x(slide, tissue_mask, geometry)
    return histogram


def process_target_slide(mask_file, slide_path, reference_hist, model, device, args, qc):
    """Classify complete tiles and summarize one slide."""
    print(f"Target: {slide_path.name}", flush=True)
    with TiffSlide(slide_path, mpp_x=args.mpp) as slide:
        geometry = get_20x_geometry(slide)
        width20, height20, sx, sy = geometry
        print(f"  Level 0: {slide.dimensions}; configured MPP: {args.mpp}; "
              f"20x: {width20} x {height20}; scale: ({sx:.3f}, {sy:.3f})")

        # Only compute tissue masks and full-slide histograms when matching is enabled.
        hist_mask = None
        lut = None
        if reference_hist is not None:
            thumbnail, hist_mask = generate_tissue_mask(slide)
            thumbnail.save(qc / f"{slide_path.stem}_thumbnail.png")
            hist_mask.save(qc / f"{slide_path.stem}_tissue_mask.png")
            source_hist = tissue_histograms_full_20x(slide, hist_mask, geometry)
            lut = matching_lookup(source_hist, reference_hist)
        else:
            print("  Histogram matching disabled; using original 20x RGB patches.")

        # The tumour-bed ROI controls tile admission independently of tissue matching.
        with Image.open(mask_file) as mask_img:
            roi_mask = mask_img.convert("L").copy()
        mw, mh = roi_mask.size
        if abs(mw * height20 - mh * width20) > 2 * max(width20, height20):
            raise ValueError("Mask aspect ratio differs from slide. Use the unpadded mask.")
        if set(np.unique(np.asarray(roi_mask))) - {0, 255}:
            raise ValueError("Expected a binary mask encoded as 0 and 255")
        # Use a compact class-index mask rather than an in-memory RGB WSI array.
        # Pixel labels are: 0=empty; 1=viable; 2=fibrosis; 3=necrosis;
        #                   4=hemorrhage; 5=dying.
        class_image = np.zeros((height20, width20), dtype=np.uint8)
        counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

        for y in range(0, height20, STRIDE):
            if (y // STRIDE) % 20 == 0:
                print(f"  Inference: {100 * y / height20:.2f}%", flush=True)
            for x in range(0, width20, STRIDE):
                if x + PATCH_SIZE > width20 or y + PATCH_SIZE > height20:
                    continue

                roi_patch = mask_for_block(
                    roi_mask, x, y, PATCH_SIZE, PATCH_SIZE,
                    width20, height20, threshold=127
                )
                if np.count_nonzero(roi_patch) < PATCH_SIZE * PATCH_SIZE * MIN_ROI_FRACTION:
                    continue

                patch = read_20x_block(slide, x, y, PATCH_SIZE, PATCH_SIZE, sx, sy)
                if not is_valid_patch(patch):
                    continue
                if lut is not None:
                    tissue_patch = mask_for_block(
                        hist_mask, x, y, PATCH_SIZE, PATCH_SIZE, width20, height20
                    )
                    matched = match_tissue_patch(patch, tissue_patch, lut)
                else:
                    matched = patch

                tensor = normalized(matched.copy()).float().unsqueeze(0).to(device)
                with torch.inference_mode():
                    output = model(tensor)
                    if output.shape != (1, 5) or not torch.isfinite(output).all():
                        raise ValueError("Expected five finite classifier scores")
                    cls = int(torch.argmax(output, dim=1).item())
                if cls not in counts:
                    raise ValueError(f"Unexpected class {cls}; expected classes 0-4")
                counts[cls] += 1
                class_image[y:y + PATCH_SIZE, x:x + PATCH_SIZE] = cls + 1

    output = args.output / (slide_path.stem + "_label.png")
    save_color_mask(class_image, output, args.indexed)
    return summarize(slide_path.stem, counts)
