# DocScan CV — Document Scanner & Image Analysis Toolkit

A comprehensive command-line computer vision toolkit built with **OpenCV** and **Python**, covering document scanning, image enhancement, edge detection, segmentation, and feature analysis. This project demonstrates core Computer Vision concepts through a modular, well-documented codebase and fully executable CLI pipeline.

---

## Table of Contents

- [Features](#features)
- [Computer Vision Concepts Covered](#computer-vision-concepts-covered)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
  - [Quick Start (Demo)](#quick-start-demo)
  - [Document Scanning](#document-scanning)
  - [Image Enhancement](#image-enhancement)
  - [Edge Detection](#edge-detection)
  - [Segmentation](#segmentation)
  - [Feature Detection](#feature-detection)
  - [Full Analysis](#full-analysis)
  - [Batch Processing](#batch-processing)
- [Running Tests](#running-tests)
- [Sample Outputs](#sample-outputs)
- [Architecture](#architecture)
- [Dependencies](#dependencies)

---

## Features

| Feature | Description |
|---|---|
| **Document Scanning** | Detect document boundaries and apply perspective correction |
| **Image Enhancement** | CLAHE, denoising (NLM), sharpening, brightness/contrast |
| **Edge Detection** | Canny (manual & auto-threshold), Sobel, Laplacian |
| **Thresholding** | Adaptive (Gaussian/mean), Otsu's automatic thresholding |
| **Morphological Ops** | Erosion, dilation, opening, closing, gradient |
| **Contour Analysis** | Detection, approximation, geometric property extraction |
| **Perspective Transform** | 4-point homography for bird's-eye view extraction |
| **Segmentation** | HSV color-based, watershed, K-means color clustering |
| **Feature Detection** | ORB keypoints, Harris corner detection |
| **Batch Processing** | Process entire directories of images |
| **Histogram Analysis** | Per-channel histogram visualization |

---

## Computer Vision Concepts Covered

1. **Image Preprocessing** — resizing, color space conversion (BGR → Gray, HSV, LAB), noise reduction
2. **Gaussian, Bilateral & Median Filtering** — different noise reduction strategies
3. **Edge Detection** — Canny (multi-stage with hysteresis), Sobel (gradient-based), Laplacian (second derivative)
4. **Contour Detection** — finding, sorting, and approximating contours using Douglas-Peucker algorithm
5. **Perspective Transformation** — 4-point homography, point ordering, `warpPerspective`
6. **Thresholding** — adaptive (local neighborhood), Otsu's (histogram-based optimal threshold)
7. **CLAHE** — Contrast Limited Adaptive Histogram Equalization for local contrast enhancement
8. **Morphological Operations** — erosion, dilation, opening, closing, morphological gradient
9. **Image Segmentation** — HSV color thresholding, marker-based watershed, K-means clustering
10. **Feature Detection** — ORB (Oriented FAST and Rotated BRIEF), Harris corner detector
11. **Histogram Analysis** — per-channel pixel intensity distribution
12. **Image Sharpening** — unsharp masking technique
13. **Non-Local Means Denoising** — patch-based denoising

---

## Project Structure

```
docscan-cv/
├── main.py                         # CLI entry point with 8 subcommands
├── requirements.txt                # Python dependencies
├── generate_samples.py             # Synthetic test image generator
├── .gitignore
│
├── scanner/                        # Core CV modules
│   ├── __init__.py
│   ├── preprocessing.py            # Resize, color convert, blur
│   ├── edge_detection.py           # Canny, Sobel, Laplacian
│   ├── contour_analysis.py         # Contour finding & properties
│   ├── perspective_transform.py    # 4-point perspective warp
│   ├── enhancement.py              # CLAHE, threshold, sharpen, denoise
│   └── segmentation.py             # Color, watershed, K-means
│
├── utils/                          # Utility helpers
│   ├── __init__.py
│   └── io_helpers.py               # Load, save, grids, histograms
│
├── tests/                          # Unit tests
│   └── test_pipeline.py
│
├── samples/                        # Generated sample images
│   └── (auto-generated via generate_samples.py)
│
└── output/                         # Processing results
    └── (auto-generated)
```

---

## Setup & Installation

### Prerequisites

- **Python 3.8+** (tested on 3.9, 3.10, 3.11)
- **pip** package manager

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/docscan-cv.git
   cd docscan-cv
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python main.py --help
   ```

---

## Usage

### Quick Start (Demo)

Run the full demonstration with auto-generated sample images:

```bash
python main.py demo
```

This generates 4 synthetic test images and runs all 6 processing pipelines (scan, edges, enhance, segment, features, analyze). All results are saved to `output/`.

### Document Scanning

Detect a document in a photo and extract it with perspective correction:

```bash
python main.py scan path/to/document_photo.jpg
python main.py scan path/to/image.png -o results/
```

**Pipeline:** Preprocess → Edge Detection → Contour Finding → Perspective Transform → Enhancement

### Image Enhancement

Apply multiple enhancement techniques and compare results:

```bash
python main.py enhance path/to/image.jpg
```

**Techniques applied:** CLAHE, Non-Local Means Denoising, Sharpening, Adaptive Threshold, Otsu's Threshold, Morphological Gradient

### Edge Detection

Compare Canny, Auto-Canny, Sobel (X/Y/magnitude), and Laplacian detectors:

```bash
python main.py edges path/to/image.jpg
```

### Segmentation

Run watershed segmentation, K-means color clustering, and HSV color thresholding:

```bash
python main.py segment path/to/image.jpg
```

### Feature Detection

Detect ORB keypoints and Harris corners:

```bash
python main.py features path/to/image.jpg
python main.py features path/to/image.jpg --max-features 1000
```

### Full Analysis

Run all analysis techniques on a single image:

```bash
python main.py analyze path/to/image.jpg
```

**Outputs:** Image info, histograms, edge maps, contour analysis, feature detection, dominant colors

### Batch Processing

Process all images in a directory:

```bash
python main.py batch path/to/image_folder/ -o batch_results/
```

---

## Running Tests

Execute the test suite to validate all modules:

```bash
python -m tests.test_pipeline
```

Or directly:

```bash
python tests/test_pipeline.py
```

Expected output:
```
============================================================
  Document Scanner — Test Suite
============================================================

  [PASS] Preprocessing module
  [PASS] Edge detection module
  [PASS] Contour analysis module
  [PASS] Perspective transform module
  [PASS] Enhancement module
  [PASS] Segmentation module
  [PASS] I/O helpers module

============================================================
  Results: 7 passed, 0 failed out of 7 tests
============================================================
```

---

## Sample Outputs

The `generate_samples.py` script creates 4 test images:

| Sample | Purpose |
|---|---|
| `document_sample.png` | Simulated document on a desk (scanning) |
| `shapes_sample.png` | Geometric shapes (contour & segmentation) |
| `noisy_sample.png` | Gaussian + salt-and-pepper noise (denoising) |
| `low_contrast_sample.png` | Low contrast image (CLAHE enhancement) |

Generate them manually:
```bash
python generate_samples.py
```

---

## Architecture

```
Input Image
    │
    ├──► Preprocessing (resize, grayscale, blur)
    │         │
    │         ├──► Edge Detection (Canny / Sobel / Laplacian)
    │         │         │
    │         │         └──► Contour Analysis (find, approximate, properties)
    │         │                   │
    │         │                   └──► Perspective Transform (4-point warp)
    │         │                             │
    │         │                             └──► Enhancement (CLAHE, threshold)
    │         │                                       │
    │         │                                       └──► Output: Scanned Document
    │         │
    │         ├──► Segmentation (color / watershed / K-means)
    │         │
    │         ├──► Feature Detection (ORB / Harris)
    │         │
    │         └──► Histogram Analysis
    │
    └──► Output Directory (images, comparison grids, histograms)
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8.0 | Core computer vision operations |
| `numpy` | ≥ 1.24.0 | Array manipulation and math |
| `matplotlib` | ≥ 3.7.0 | Visualization and plotting |
| `scikit-image` | ≥ 0.21.0 | Additional image processing |

All dependencies are installable via pip — no system-level packages required.

---

## License

This project is released under the MIT License.
