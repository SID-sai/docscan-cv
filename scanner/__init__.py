"""
Document Scanner & Image Analysis Toolkit
==========================================
A comprehensive computer vision pipeline for document scanning,
image enhancement, edge detection, and visual analysis.

Modules:
    preprocessing   - Image resizing, color conversion, noise reduction
    edge_detection  - Canny, Sobel, and Laplacian edge detectors
    contour_analysis - Contour finding, approximation, and property extraction
    perspective_transform - Four-point perspective correction
    enhancement     - CLAHE, thresholding, sharpening, denoising
    segmentation    - Color-based and watershed segmentation
"""

from .preprocessing import preprocess_image, resize_image, to_grayscale
from .edge_detection import detect_edges
from .contour_analysis import find_document_contour, draw_contours
from .perspective_transform import four_point_transform
from .enhancement import enhance_document, apply_clahe
from .segmentation import segment_by_color, watershed_segmentation
