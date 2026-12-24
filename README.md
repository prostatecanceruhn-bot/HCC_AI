# HCC_AI

AI tools for hepatocellular carcinoma (HCC) whole-slide images. They find the tumour bed on a slide, then measure how much of it is viable tumour, fibrosis, necrosis and haemorrhage.

**Research use only.** Not for clinical diagnosis.

| Folder | What it is | Who needs it |
| --- | --- | --- |
| [`hcc/`](hcc/) | Python command-line pipeline for tumour-bed segmentation and tissue classification | Researchers processing slides in batches |
| [`qupath-extension-hcc/`](qupath-extension-hcc/) | Extension that runs the models inside [QuPath](https://qupath.github.io) with two buttons | Anyone analysing slides. |

**The model weights are not in this repository.** Request them from the study team. Slides and patient data are not included either.

**Contents:** [Python pipeline](#python-pipeline) · [Install the extension](#install-the-qupath-extension-windows) · [Use the extension](#use-the-qupath-extension) · [Build from source](#build-the-extension-from-source)

## Python pipeline

The [`hcc/`](hcc/) package covers segmentation and five-class patch inference with slide-level reporting. Training and tumour-level aggregation are outside this release. Clinical images are excluded.

The Python pipeline uses PyTorch checkpoints, while the extension uses ONNX files. The segmentation models are not interchangeable: the first input has 5 channels here and 7 in the ONNX version, which repeats the intensity map three times. The Python pipeline also reports dying tumour as a separate fifth class, which the extension counts as necrosis.

### Install

Run commands from the repository root. The suggested environment is Python 3.11 on Linux with a compatible PyTorch and torchvision pair. Dependency ranges are provided for installation. The original training environment was unavailable.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m hcc run --help
```

The OpenSlide Python bindings need a native library. If no openslide-bin wheel is available for your platform, install OpenSlide separately and omit that line from the requirements. For GPU use, install a compatible CUDA build of PyTorch and torchvision before installing the remaining requirements.

### Prepare slide inputs

Place de-identified slides directly inside `data/slides/`. The CLI scans .svs, .tif, .tiff and .ndpi files readable by OpenSlide. Use unique filename stems. For example, `data/slides/example.svs` produces a folder named `example`. Filenames also appear in logs. Keep private inputs and outputs outside version control.

The auxiliary classifier uses [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI). Its configuration may require authorized Hugging Face access or a populated local cache.

### Segment whole slides

Use `run` to process slides in one pass. To inspect intermediate maps, run `prepare` first and pass its output directory to `predict`. Check the required arguments for each stage with these commands.

```bash
python -m hcc run --help
python -m hcc prepare --help
python -m hcc predict --help
```

For example, set `--input data/slides --output results/run01` for a combined run. Choose a fresh output directory each time. The default device is CUDA when available and CPU otherwise. Override it with `--device cpu` or `--device cuda`.

#### Input maps for tumour-bed segmentation

For each whole-slide image (WSI), the preprocessing pipeline generates four spatially aligned 1024 × 1024 maps and a metadata file.

| File | Description |
| --- | --- |
| `rgb.png` | The RGB slide image, resized to preserve its aspect ratio and padded with white to form a square. |
| `edge.png` | A Canny edge map that highlights tissue contours and other structural boundaries. |
| `intensity.png` | A grayscale map of pixel brightness across the slide. |
| `auxiliary.png` | A binary mask from the UNI-based patch classifier that helps the U-Net locate the tumour bed. |
| `geometry.json` | Metadata recording the original slide dimensions and the pyramid level used for the RGB image. The dimensions determine how much padding to remove from the predicted mask. |

The first U-Net encoder receives five channels from the RGB image (three), the edge map (one) and the grayscale intensity map (one). The second encoder receives four channels from the RGB image (three) and the auxiliary mask (one).

#### Read the results

`run` writes prepared maps and predictions together. `predict` writes only predictions. Each slide folder contains a 1024 × 1024 grayscale `mask.png` with 255 for foreground and 0 for background. When geometry is present, `mask_cropped.png` removes the padding. An 80000 × 40000 slide yields a 1024 × 512 crop. Both masks remain at thumbnail resolution. Register them to slide coordinates before overlaying them on a viewer.

For separate white-background annotations, convert every non-white pixel to foreground without resizing. Use lossless annotations, since even nearly white pixels count as foreground.

```bash
python -m hcc.annotation data/annotation.png data/binary.png
```

### Inference details

1. Fit the RGB pyramid level to the canvas using nearest-neighbour resizing. The selected RGB level is recorded in geometry.json. Override automatic selection with `--level 1` if appropriate. Levels exceeding 100 million pixels are rejected to limit memory use. Use a coarser pyramid level or prepared maps in that case.
2. Read complete, non-overlapping 224 × 224 level-zero tiles. Retain tiles with mean below 235 and standard deviation above 3.6 across RGB values. Classes 5, 6 and 7 mark foreground. Partial border tiles remain background. Check the scan resolution against the training data, as tiles are sampled in pixels without physical-scale correction.
3. Normalize RGB with ImageNet means and standard deviations. Scale the single-channel edge, intensity and auxiliary maps to [0, 1]. Concatenate RGB, edge and intensity for branch one and RGB plus auxiliary mask for branch two.
4. Apply the sigmoid probability threshold strictly above 0.5 by default, preserving the original rounding behaviour at equality.

### Five-class component evaluation

Use this step to measure predicted patch composition within a tumour-bed region of interest (ROI). It produces one row per slide. It does not compute accuracy, F1, agreement with pathologists or tumour-level percentages across multiple slides.

#### Required inputs

- **Targets** are 8-bit TIFF slides, one per stem, in a directory or a text file of paths, one per line relative to the working directory or absolute. An SVS list entry requires a same-stem TIFF alongside it. Use a list to select a subset. The classifier reads TIFFs through tifffile and Zarr independently of OpenSlide.
- **Masks** come from segmentation. Pair `data/targets/example.tif` with `results/run01/example/mask_cropped.png`. A flat folder of `example.png` or `example_label.png` also works. Provide exactly one unpadded 0/255 binary ROI per target. Check that each mask covers the same field of view and orientation as its TIFF. The padded square `mask.png` can misalign the ROI.
- **Native pixel size** must be supplied in µm/pixel. Use 0.25 only for confirmed 0.25 µm/pixel targets. For native 0.50 µm/pixel slides use `--mpp 0.50`. Run different resolutions separately. The code assumes square pixels.

#### Configure classification

Run `python -m hcc.classify --help` to see all required arguments. For the example above, set `--slides data/targets --masks results/run01` and choose a new output directory with `--output`.

#### Stain normalization via tissue-only histogram matching

To reduce staining variability across institutions, the classification pipeline can match the colour distribution of each target whole-slide image to a reference cohort. It applies stain normalization after patch selection and before five-class prediction. Background pixels retain their original RGB values.

**Enable stain normalization** by adding `--references data/references --count 80 --seed 42` to the classification command. These settings reproduce the study’s sampling procedure. To reproduce the same sample, use the same reference pool and filenames.

1. The pipeline sorts the SVS paths and randomly samples 80 reference slides without replacement using seed 42. Use an independent reference cohort scanned at approximately 20× at level zero. If resolution metadata are missing, the reader warns and assumes 20×.
2. For each reference and target slide, the pipeline identifies tissue on a thumbnail. It then uses that mask to select tissue pixels at 20× resolution for the red, green and blue histograms.
3. The pipeline pools the reference histograms and uses empirical cumulative distribution functions to map each target slide’s colour intensities to the reference distribution, one channel at a time. It applies the mapping only to tissue pixels in accepted patches.

Inspect the sampled filenames, thumbnails and tissue masks in `tissue_mask_QC/`. The tissue mask determines which pixels undergo stain normalization. The tumour-bed mask determines which patches enter classification.

**To run without stain normalization**, omit both `--references` and `--count`. This is the default when no reference folder is supplied.

#### Device and output format

Use `--device cpu` or `--device cuda` to override automatic selection. The default RGB label PNG can use considerable memory. The optional `--indexed` mode preserves the colours with a palette. Both modes allocate a full 20× class grid in RAM.

#### Interpret the outputs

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

## Install the QuPath extension (Windows)

You need:

- Windows 10 or 11
- [QuPath](https://qupath.github.io) 0.7.0
- `HCC.zip` from the study team, which contains the extension and the models
- An NVIDIA graphics card (recommended). Without one, the extension runs on the processor and is much slower.

### Step 1. Check for an NVIDIA graphics card

1. Press **Ctrl + Shift + Esc** to open Task Manager, then click **Performance**.
2. Click each **GPU** entry. The card's name appears in the top-right corner.
3. If a name starts with **NVIDIA**, continue with step 2. If you only see Intel or AMD, skip to [step 4](#step-4-install-the-extension).

### Step 2. Update the NVIDIA driver

1. Go to [nvidia.com/en-us/drivers](https://www.nvidia.com/en-us/drivers/) and select your card and Windows version. For a laptop, choose the Laptop series.
2. Click **Find**, then **View** next to **NVIDIA Studio Driver**, then **Download**.
3. Open the file and choose **Express** installation. The screen may flicker or go black for a moment.
4. Restart the computer.

### Step 3. Install CUDA, cuDNN and the Visual C++ runtime

**CUDA.** Use version **12.x**, for example 12.8. Versions 11.x and 13.x may not work.

1. Open the [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive) and click a 12.x version.
2. Select **Windows → x86_64 → your Windows version → exe (local)** and download it.
3. Open the file and choose **Express**.

**cuDNN**

1. Open the [cuDNN download page](https://developer.nvidia.com/cudnn-downloads), select **Windows → x86_64 → your Windows version → exe (local)**, then install it with **Express**.
2. In File Explorer, find the cuDNN folder for CUDA 12 and copy its path. The version numbers may differ on your computer. For example:

   ```
   C:\Program Files\NVIDIA\CUDNN\v9.26\bin\12.9\x64
   ```

3. In Windows search, type **environment variables** and open **Edit the system environment variables → Environment Variables**.
4. Under **System variables**, select **Path**, click **Edit → New**, paste the path and click **OK** in every window.

**Visual C++ runtime**

1. Download and run [vc_redist.x64.exe](https://aka.ms/vc14/vc_redist.x64.exe). If it says it is already installed, close it.

**Restart the computer.**

### Step 4. Install the extension

1. Open QuPath and click **Extensions → Manage extensions → Open extension directory**. Leave the folder window open and close QuPath.
2. Open `HCC.zip`, select everything inside and drag it into that folder. The `hcc-jar` and `models` folders must sit directly in the extensions folder:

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

   Keep any other files that came in the zip, and do not rename them.
3. Reopen QuPath. **HCC algorithm** now appears in the **Extensions** menu.

## Use the QuPath extension

> **Warning:** **Tumor bed classification** deletes every existing annotation and detection on the open slide before adding its results. To keep your annotations, save or export them first.

1. **Open a slide** in QuPath, preferably inside a project so that you can save the results.
2. Click **Extensions → HCC algorithm**. A small window with two buttons opens.
3. Click **Tumor bed identification**. The extension analyses the whole slide and outlines the tumour bed in red, as annotations with the class `Tumor`.
4. **Check the outline.** Edit, delete or redraw it with QuPath's annotation tools if needed. Before running this step again, delete the old outline, because new outlines are added to the existing ones.
5. Click **Tumor bed classification**. The extension analyses every annotation with the class `Tumor`. If there are none, it uses the annotations you have selected, so you can also draw a region yourself and skip step 3.
6. **Choose where to save the PDF report**, or cancel to skip it.

Large slides can take a while. The buttons are disabled while the extension is working.

### Results

Classification replaces the outline with one coloured annotation per tissue class:

| Class | Colour |
| --- | --- |
| Viable Tumor | Red |
| Fibrosis | Green |
| Necrosis (includes dying tumour) | Yellow |
| Hemorrhage | Magenta |

- **Percentages:** open the **Annotations** tab and select the annotation named `stats`. Each percentage is the share of classified image tiles assigned to that class.
- **PDF report:** lists the percentage and the area in mm² of each class.

Save the slide data in QuPath (**File → Save**) to keep the results.

## Build the extension from source

Only needed if you want to change the code. Install a Java 25 JDK, for example from [Adoptium](https://adoptium.net/), then run:

```powershell
cd qupath-extension-hcc
.\gradlew.bat shadowJar
```

Copy the file ending in `-all.jar` from `qupath-extension-hcc/build/libs/` to the `hcc-jar` folder shown in [step 4](#step-4-install-the-extension), replacing the old one. The models are not part of the build and must be added separately.

## Attribution and licensing

Credit the model providers and the HCC study when citing this work. Publication details and a project licence have not yet been supplied. Respect third-party licensing terms and clinical data restrictions.
