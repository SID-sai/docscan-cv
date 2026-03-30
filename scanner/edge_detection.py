"""
Edge Detection Module
=====================
Implements multiple edge detection algorithms to identify boundaries
and transitions in images. Edge detection is a fundamental step in
document scanning, as it highlights the document's outline.

Algorithms implemented:
    - Canny: Multi-stage detector with hysteresis thresholding
    - Sobel: First-order derivative-based gradient detection
    - Laplacian: Second-order derivative-based zero-crossing detection

Key Concepts:
    - Image gradients and derivatives
    - Non-maximum suppression
    - Hysteresis thresholding
    - Gradient magnitude and direction
"""

import cv2
import numpy as np


def canny_edge_detection(image, low_threshold=50, high_threshold=150):
    """
    Apply the Canny edge detection algorithm.

    The Canny detector is a multi-stage algorithm:
    1. Gaussian smoothing to reduce noise
    2. Compute gradient intensity and direction (Sobel operators)
    3. Non-maximum suppression to thin edges
    4. Hysteresis thresholding with two thresholds to determine true edges

    Parameters:
        image (np.ndarray): Grayscale input image.
        low_threshold (int): Lower bound for hysteresis; edges below are discarded.
        high_threshold (int): Upper bound; edges above are kept as strong edges.

    Returns:
        np.ndarray: Binary edge map (0 or 255).
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(image, low_threshold, high_threshold)


def auto_canny(image, sigma=0.33):
    """
    Automatic Canny edge detection with adaptive thresholds computed
    from the median pixel intensity. This removes the need to manually
    tune low and high threshold values.

    The thresholds are set as:
        low  = (1 - sigma) * median
        high = (1 + sigma) * median

    Parameters:
        image (np.ndarray): Grayscale input image.
        sigma (float): Controls threshold spread around the median.

    Returns:
        np.ndarray: Binary edge map.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    median_val = np.median(image)
    low = int(max(0, (1.0 - sigma) * median_val))
    high = int(min(255, (1.0 + sigma) * median_val))
    return cv2.Canny(image, low, high)


def sobel_edge_detection(image, ksize=3):
    """
    Apply Sobel edge detection to compute image gradients.

    Sobel uses two 3×3 convolution kernels to approximate the first
    derivative in the x and y directions. The gradient magnitude
    combines both directional responses.

    Parameters:
        image (np.ndarray): Grayscale input image.
        ksize (int): Sobel kernel size (1, 3, 5, or 7).

    Returns:
        dict: {
            'gradient_x': horizontal gradient,
            'gradient_y': vertical gradient,
            'magnitude': combined gradient magnitude (uint8)
        }
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    magnitude = np.uint8(np.clip(magnitude / magnitude.max() * 255, 0, 255))

    return {
        "gradient_x": np.uint8(np.abs(grad_x)),
        "gradient_y": np.uint8(np.abs(grad_y)),
        "magnitude": magnitude,
    }


def laplacian_edge_detection(image, ksize=3):
    """
    Apply Laplacian edge detection using second-order derivatives.

    The Laplacian computes the sum of second partial derivatives,
    detecting edges as zero-crossings. It is more sensitive to noise
    than Sobel or Canny but detects edges in all directions equally.

    Parameters:
        image (np.ndarray): Grayscale input image.
        ksize (int): Aperture size for the Laplacian kernel.

    Returns:
        np.ndarray: Absolute Laplacian response (uint8).
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=ksize)
    return np.uint8(np.abs(laplacian))


def detect_edges(image, method="canny", **kwargs):
    """
    Unified edge detection interface supporting multiple algorithms.

    Parameters:
        image (np.ndarray): Grayscale input image.
        method (str): Edge detection algorithm — 'canny', 'auto_canny',
                       'sobel', or 'laplacian'.
        **kwargs: Additional parameters forwarded to the chosen detector.

    Returns:
        np.ndarray or dict: Edge map (or dict for Sobel with gradients).

    Raises:
        ValueError: If an unknown method name is provided.
    """
    detectors = {
        "canny": canny_edge_detection,
        "auto_canny": auto_canny,
        "sobel": sobel_edge_detection,
        "laplacian": laplacian_edge_detection,
    }

    if method not in detectors:
        raise ValueError(
            f"Unknown edge detection method: '{method}'. "
            f"Choose from: {list(detectors.keys())}"
        )

    return detectors[method](image, **kwargs)
