"""
Image Preprocessing Module
==========================
Provides fundamental image preprocessing operations including resizing,
color space conversion, and noise reduction. These operations prepare
raw images for downstream analysis in the document scanning pipeline.

Key Concepts:
    - Color space conversion (BGR → Grayscale, HSV, LAB)
    - Gaussian and bilateral filtering for noise reduction
    - Image resizing while preserving aspect ratio
"""

import cv2
import numpy as np


def resize_image(image, max_dimension=800):
    """
    Resize an image so its largest dimension does not exceed max_dimension,
    while preserving the original aspect ratio.

    Parameters:
        image (np.ndarray): Input image (BGR format).
        max_dimension (int): Maximum allowed width or height in pixels.

    Returns:
        tuple: (resized_image, scale_factor) where scale_factor can be used
               to map coordinates back to the original image size.
    """
    height, width = image.shape[:2]

    if max(height, width) <= max_dimension:
        return image.copy(), 1.0

    if height > width:
        scale = max_dimension / height
    else:
        scale = max_dimension / width

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(image, (new_width, new_height),
                         interpolation=cv2.INTER_AREA)
    return resized, scale


def to_grayscale(image):
    """
    Convert a BGR image to grayscale using OpenCV's weighted sum formula:
    gray = 0.299*R + 0.587*G + 0.114*B

    Parameters:
        image (np.ndarray): Input BGR image.

    Returns:
        np.ndarray: Single-channel grayscale image.
    """
    if len(image.shape) == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_hsv(image):
    """
    Convert a BGR image to HSV (Hue, Saturation, Value) color space.
    HSV separates color information (hue) from intensity (value),
    making it useful for color-based segmentation.

    Parameters:
        image (np.ndarray): Input BGR image.

    Returns:
        np.ndarray: HSV image with 3 channels.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def to_lab(image):
    """
    Convert a BGR image to CIELAB color space.
    LAB separates lightness (L) from color (a, b channels),
    providing perceptually uniform color differences.

    Parameters:
        image (np.ndarray): Input BGR image.

    Returns:
        np.ndarray: LAB image with 3 channels.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def apply_gaussian_blur(image, kernel_size=5):
    """
    Apply Gaussian blur to reduce high-frequency noise.
    Uses a kernel_size x kernel_size Gaussian kernel with
    automatically computed standard deviation.

    Parameters:
        image (np.ndarray): Input image (grayscale or BGR).
        kernel_size (int): Size of the Gaussian kernel (must be odd).

    Returns:
        np.ndarray: Blurred image.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """
    Apply bilateral filter for edge-preserving noise reduction.
    Unlike Gaussian blur, bilateral filtering smooths flat regions
    while keeping edges sharp by considering both spatial distance
    and color similarity.

    Parameters:
        image (np.ndarray): Input image.
        d (int): Diameter of the pixel neighborhood.
        sigma_color (float): Filter sigma in the color space.
        sigma_space (float): Filter sigma in the coordinate space.

    Returns:
        np.ndarray: Filtered image with reduced noise but preserved edges.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_median_blur(image, kernel_size=5):
    """
    Apply median blur filter, effective for salt-and-pepper noise removal.
    Replaces each pixel with the median of its neighborhood.

    Parameters:
        image (np.ndarray): Input image.
        kernel_size (int): Aperture size (must be odd and > 1).

    Returns:
        np.ndarray: Median-filtered image.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.medianBlur(image, kernel_size)


def preprocess_image(image, max_dim=800, blur_method="gaussian", blur_ksize=5):
    """
    Full preprocessing pipeline: resize → grayscale → blur.
    Prepares a raw image for edge detection and contour analysis.

    Parameters:
        image (np.ndarray): Input BGR image.
        max_dim (int): Maximum dimension for resizing.
        blur_method (str): One of 'gaussian', 'bilateral', or 'median'.
        blur_ksize (int): Kernel size for blurring.

    Returns:
        dict: {
            'original': original resized BGR image,
            'grayscale': grayscale version,
            'blurred': noise-reduced grayscale image,
            'scale': scale factor used for resizing
        }
    """
    resized, scale = resize_image(image, max_dim)
    gray = to_grayscale(resized)

    blur_functions = {
        "gaussian": lambda img: apply_gaussian_blur(img, blur_ksize),
        "bilateral": lambda img: apply_bilateral_filter(img),
        "median": lambda img: apply_median_blur(img, blur_ksize),
    }
    blur_fn = blur_functions.get(blur_method, blur_functions["gaussian"])
    blurred = blur_fn(gray)

    return {
        "original": resized,
        "grayscale": gray,
        "blurred": blurred,
        "scale": scale,
    }
