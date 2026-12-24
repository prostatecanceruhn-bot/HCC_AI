# HCC tumour-bed segmentation and component classification

**Research use only.** This repository covers segmentation and five-class patch inference with slide-level reporting. Training and tumour-level aggregation are outside this release. Clinical images are excluded.

## Repository contents

| Folder | Contents |
| --- | --- |
| [`hcc/`](hcc/) | Python workflow for tumour-bed segmentation and component classification |
| [`qupath-extension-hcc/`](qupath-extension-hcc/) | QuPath extension for tumour-bed identification and classification |

## Install

Run commands from the repository root. The suggested environment is Python 3.11 on Linux with a compatible PyTorch and torchvision pair. Dependency ranges are provided for installation. The original training environment was unavailable.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m hcc run --help
```

The OpenSlide Python bindings need a native library. If no openslide-bin wheel is available for your platform, install OpenSlide separately and omit that line from the requirements. For GPU use, install a compatible CUDA build of PyTorch and torchvision before installing the remaining requirements.

## Prepare slide inputs

Place de-identified slides directly inside `data/slides/`. The CLI scans .svs, .tif, .tiff and .ndpi files readable by OpenSlide. Use unique filename stems. For example, `data/slides/example.svs` produces a folder named `example`. Filenames also appear in logs. Keep private inputs and outputs outside version control.

The auxiliary classifier uses [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI). Its configuration may require authorized Hugging Face access or a populated local cache.

## Segment whole slides

Use `run` to process slides in one pass. To inspect intermediate maps, run `prepare` first and pass its output directory to `predict`. Check the required arguments for each stage with these commands.

```bash
python -m hcc run --help
python -m hcc prepare --help
python -m hcc predict --help
```

For example, set `--input data/slides --output results/run01` for a combined run. Choose a fresh output directory each time. The default device is CUDA when available and CPU otherwise. Override it with `--device cpu` or `--device cuda`.

### Input maps for tumour-bed segmentation

For each whole-slide image (WSI), the preprocessing pipeline generates four spatially aligned 1024 × 1024 maps and a metadata file.

| File | Description |
| --- | --- |
| `rgb.png` | The RGB slide image, resized to preserve its aspect ratio and padded with white to form a square. |
| `edge.png` | A Canny edge map that highlights tissue contours and other structural boundaries. |
| `intensity.png` | A grayscale map of pixel brightness across the slide. |
| `auxiliary.png` | A binary mask from the UNI-based patch classifier that helps the U-Net locate the tumour bed. |
| `geometry.json` | Metadata recording the original slide dimensions and the pyramid level used for the RGB image. The dimensions determine how much padding to remove from the predicted mask. |

The first U-Net encoder receives five channels from the RGB image (three), the edge map (one) and the grayscale intensity map (one). The second encoder receives four channels from the RGB image (three) and the auxiliary mask (one).

### Read the results

`run` writes prepared maps and predictions together. `predict` writes only predictions. Each slide folder contains a 1024 × 1024 grayscale `mask.png` with 255 for foreground and 0 for background. When geometry is present, `mask_cropped.png` removes the padding. An 80000 × 40000 slide yields a 1024 × 512 crop. Both masks remain at thumbnail resolution. Register them to slide coordinates before overlaying them on a viewer.

For separate white-background annotations, convert every non-white pixel to foreground without resizing. Use lossless annotations, since even nearly white pixels count as foreground.

```bash
python -m hcc.annotation data/annotation.png data/binary.png
```

## Inference details

1. Fit the RGB pyramid level to the canvas using nearest-neighbour resizing. The selected RGB level is recorded in geometry.json. Override automatic selection with `--level 1` if appropriate. Levels exceeding 100 million pixels are rejected to limit memory use. Use a coarser pyramid level or prepared maps in that case.
2. Read complete, non-overlapping 224 × 224 level-zero tiles. Retain tiles with mean below 235 and standard deviation above 3.6 across RGB values. Classes 5, 6 and 7 mark foreground. Partial border tiles remain background. Check the scan resolution against the training data, as tiles are sampled in pixels without physical-scale correction.
3. Normalize RGB with ImageNet means and standard deviations. Scale the single-channel edge, intensity and auxiliary maps to [0, 1]. Concatenate RGB, edge and intensity for branch one and RGB plus auxiliary mask for branch two.
4. Apply the sigmoid probability threshold strictly above 0.5 by default, preserving the original rounding behaviour at equality.

## Five-class component evaluation

Use this step to measure predicted patch composition within a tumour-bed region of interest (ROI). It produces one row per slide. It does not compute accuracy, F1, agreement with pathologists or tumour-level percentages across multiple slides.

### Required inputs

- **Targets** are 8-bit TIFF slides, one per stem, in a directory or a text file of paths, one per line relative to the working directory or absolute. An SVS list entry requires a same-stem TIFF alongside it. Use a list to select a subset. The classifier reads TIFFs through tifffile and Zarr independently of OpenSlide.
- **Masks** come from segmentation. Pair `data/targets/example.tif` with `results/run01/example/mask_cropped.png`. A flat folder of `example.png` or `example_label.png` also works. Provide exactly one unpadded 0/255 binary ROI per target. Check that each mask covers the same field of view and orientation as its TIFF. The padded square `mask.png` can misalign the ROI.
- **Native pixel size** must be supplied in µm/pixel. Use 0.25 only for confirmed 0.25 µm/pixel targets. For native 0.50 µm/pixel slides use `--mpp 0.50`. Run different resolutions separately. The code assumes square pixels.

### Configure classification

Run `python -m hcc.classify --help` to see all required arguments. For the example above, set `--slides data/targets --masks results/run01` and choose a new output directory with `--output`.

### Stain normalization via tissue-only histogram matching

To reduce staining variability across institutions, the classification pipeline can match the colour distribution of each target whole-slide image to a reference cohort. It applies stain normalization after patch selection and before five-class prediction. Background pixels retain their original RGB values.

**Enable stain normalization** by adding `--references data/references --count 80 --seed 42` to the classification command. These settings reproduce the study’s sampling procedure. To reproduce the same sample, use the same reference pool and filenames.

1. The pipeline sorts the SVS paths and randomly samples 80 reference slides without replacement using seed 42. Use an independent reference cohort scanned at approximately 20× at level zero. If resolution metadata are missing, the reader warns and assumes 20×.
2. For each reference and target slide, the pipeline identifies tissue on a thumbnail. It then uses that mask to select tissue pixels at 20× resolution for the red, green and blue histograms.
3. The pipeline pools the reference histograms and uses empirical cumulative distribution functions to map each target slide’s colour intensities to the reference distribution, one channel at a time. It applies the mapping only to tissue pixels in accepted patches.

Inspect the sampled filenames, thumbnails and tissue masks in `tissue_mask_QC/`. The tissue mask determines which pixels undergo stain normalization. The tumour-bed mask determines which patches enter classification.

**To run without stain normalization**, omit both `--references` and `--count`. This is the default when no reference folder is supplied.

### Device and output format

Use `--device cpu` or `--device cuda` to override automatic selection. The default RGB label PNG can use considerable memory. The optional `--indexed` mode preserves the colours with a palette. Both modes allocate a full 20× class grid in RAM.

### Interpret the outputs

The classifier reads non-overlapping 224 × 224 patches at 0.50 µm/pixel. It skips incomplete borders and requires at least 5% ROI coverage, raw RGB mean below 235 and standard deviation above 3.6. Each admitted patch receives one label, including the part outside the ROI.

| Model index | Component | Excel fraction | PNG colour |
| --- | --- | --- | --- |
| 0 | Viable tumour | viable_pct | Red |
| 1 | Fibrosis | fibrosis_pct | Green |
| 2 | Necrosis | necrosis_pct | Yellow |
| 3 | Haemorrhage | hem_pct | Magenta |
| 4 | Dying tumour | dying_pct | Orange |

- `composition.xlsx` shows counts and percentages. Each fraction is the number of patches assigned to that class divided by all classified patches on that slide. A stored value of 0.25 displays as 25%. All five classes remain separate. A row marked `no_valid_patches` has zero placeholders and should be excluded from quantitative interpretation.
- `example_label.png` maps predictions at the 20× grid resolution. Black denotes unclassified pixels. Palette indices 1–5 correspond to model indices 0–4.
- `example.counts.json` stores the slide summary. `run.json` records settings and an input fingerprint. Use the same command with `--resume` to reuse complete mask and summary pairs after interruption. Changed file paths, sizes, timestamps or settings can require a fresh output directory.
- `failed_slides.txt` records slide-level errors. A failed batch exits with a nonzero status. Keep all outputs private, including filenames, logs and QC images.

See [implementation notes](CHANGES.md) for changes that can affect comparability. Before using this version for a study, compare its maps and masks against retained reference outputs under the same conditions.

## QuPath extension

The extension runs tumour-bed identification and classification inside [QuPath](https://qupath.github.io) 0.7.0. It uses ONNX models on the local computer, with CUDA when available and CPU otherwise. 

### Install the extension

These steps cover Windows 10 and 11. `HCC.zip` contains the extension and the model weights and is supplied separately. An NVIDIA graphics card is recommended. Without one, go directly to step 4. CPU inference is considerably slower.

1. **Check the graphics card.** Press Ctrl + Shift + Esc to open Task Manager and select **Performance**. The name of each GPU entry appears in the top-right corner.
2. **Update the NVIDIA driver.** Select the card and Windows version at [nvidia.com/en-us/drivers](https://www.nvidia.com/en-us/drivers/). Download the NVIDIA Studio Driver, install it with **Express** and restart the computer.
3. **Install the GPU libraries.** Restart the computer after installing all three.
   - **CUDA 12.x**, for example 12.8, from the [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive). Select Windows, x86_64, the Windows version and exe (local), then install with **Express**. Versions 11.x and 13.x may not work.
   - **cuDNN** from the [cuDNN download page](https://developer.nvidia.com/cudnn-downloads), with the same selections. Add its CUDA 12 folder to the **Path** entry under **System variables** in the Windows environment variables. An example is `C:\Program Files\NVIDIA\CUDNN\v9.26\bin\12.9\x64`. Version numbers vary by installation.
   - **Visual C++ runtime** from [vc_redist.x64.exe](https://aka.ms/vc14/vc_redist.x64.exe).
4. **Copy the extension files.** In QuPath, select **Extensions → Manage extensions → Open extension directory**, then close QuPath. Copy the full contents of `HCC.zip` into that directory without renaming any files. The expected layout is shown below.

```
extensions/
├── hcc-jar/
│   └── qupath-extension-hcc-<version>-all.jar
└── models/
    ├── auxiliary_network.onnx
    ├── dualunet.onnx
    ├── dualunet.onnx.data
    └── patch_classifier.onnx
```

Reopen QuPath. **HCC algorithm** appears in the **Extensions** menu.

### Run the extension

**Classification deletes all existing annotations and detections on the open slide.** Save or export them beforehand.

1. Open a slide and select **Extensions → HCC algorithm**.
2. Select **Tumor bed identification**. The whole slide is processed and the predicted tumour bed is added as red annotations with the class `Tumor`.
3. Inspect the outline and correct it with the QuPath annotation tools if needed. Delete the previous outline before repeating step 2, as new annotations are added to existing ones.
4. Select **Tumor bed classification**. All `Tumor` annotations are processed. If none exist, the selected annotations are used instead.
5. Choose a location for the PDF report, or cancel to skip it.

### Read the extension results

Classification adds one annotation per detected component. Dying tumour is counted as necrosis, so four classes are reported.

| Component | QuPath class | Colour |
| --- | --- | --- |
| Viable tumour | Viable Tumor | Red |
| Fibrosis | Fibrosis | Green |
| Necrosis and dying tumour | Necrosis | Yellow |
| Haemorrhage | Hemorrhage | Magenta |

- The `stats` entry in the **Annotations** tab stores the percentages. Each percentage is the number of patches assigned to that class divided by all classified patches.
- The PDF report lists the percentage and area in mm² for each class. Area requires a pixel size in the slide metadata.
- Use **File → Save** to retain the annotations and percentages.

### Build the extension from source

The build requires a Java 25 JDK. Run these commands from the repository root.

```powershell
cd qupath-extension-hcc
.\gradlew.bat shadowJar
```

The output is the `-all.jar` file in `qupath-extension-hcc/build/libs/`. Copy it to the `hcc-jar` folder in place of the previous version. The model weights are not part of the build.

## Attribution and licensing

Credit the model providers and the HCC study when citing this work. Publication details and a project licence have not yet been supplied. Respect third-party licensing terms and clinical data restrictions.
