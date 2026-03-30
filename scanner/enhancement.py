"""
Image Enhancement Module
========================
Post-processing operations to improve the visual quality and readability
of scanned documents and general images.

Techniques implemented:
    - Adaptive thresholding (mean and Gaussian weighted)
    - Otsu's automatic thresholding
    - CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Image sharpening via unsharp masking
    - Non-local means denoising
    - Brightness and contrast adjustment
    - Morphological operations (erosion, dilation, opening, closing)
"""

import cv2
import numpy as np


def adaptive_threshold(image, method="gaussian", block_size=11, c=2):
    """
    Apply adaptive thresholding to produce a binary image.
    Unlike global thresholding, the threshold value is computed for
    each pixel based on a local neighborhood, handling uneven illumination.

    Parameters:
        image (np.ndarray): Grayscale input image.
        method (str): 'mean' or 'gaussian' — weighting within the block.
        block_size (int): Size of the local neighborhood (must be odd).
        c (int): Constant subtracted from the computed threshold.

    Returns:
        np.ndarray: Binary image (0 or 255).
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if block_size % 2 == 0:
        block_size += 1

    method_flag = (cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian"
                   else cv2.ADAPTIVE_THRESH_MEAN_C)

    return cv2.adaptiveThreshold(
        image, 255, method_flag, cv2.THRESH_BINARY, block_size, c
    )


def otsu_threshold(image):
    """
    Apply Otsu's automatic thresholding.
    Otsu's method finds the optimal global threshold by minimizing
    intra-class variance (maximizing inter-class variance) across
    the image histogram.

    Parameters:
        image (np.ndarray): Grayscale input image.

    Returns:
        tuple: (threshold_value, binary_image)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    threshold_val, binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return threshold_val, binary


def apply_clahe(image, clip_limit=2.0, grid_size=(8, 8)):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Standard histogram equalization can over-amplify noise in uniform
    regions. CLAHE divides the image into tiles (grid_size) and equalizes
    each tile independently, with contrast limiting (clip_limit) to
    prevent noise amplification.

    Parameters:
        image (np.ndarray): Input image (grayscale or BGR).
        clip_limit (float): Threshold for contrast limiting.
        grid_size (tuple): Number of tiles in (rows, cols).

    Returns:
        np.ndarray: Contrast-enhanced image.
    """
    if len(image.shape) == 3:
        # Apply CLAHE on the L channel of LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        enhanced_l = clahe.apply(l_channel)

        merged = cv2.merge([enhanced_l, a_channel, b_channel])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(image)


def sharpen_image(image, strength=1.0):
    """
    Sharpen an image using unsharp masking.

    Unsharp masking works by:
    1. Creating a blurred copy of the image
    2. Subtracting the blur from the original (extracting details)
    3. Adding the detail layer back to the original with a weight

    Parameters:
        image (np.ndarray): Input image.
        strength (float): Sharpening intensity (1.0 = standard).

    Returns:
        np.ndarray: Sharpened image.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return sharpened


def denoise_image(image, strength=10):
    """
    Apply Non-Local Means Denoising.
    This algorithm replaces each pixel with a weighted average of similar
    patches throughout the image, effectively removing noise while
    preserving texture and detail.

    Parameters:
        image (np.ndarray): Input image (BGR or grayscale).
        strength (float): Filter strength — higher values remove more noise
                          but may also remove fine details.

    Returns:
        np.ndarray: Denoised image.
    """
    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, strength, strength)
    return cv2.fastNlMeansDenoising(image, None, strength)


def adjust_brightness_contrast(image, brightness=0, contrast=0):
    """
    Adjust image brightness and contrast using linear transformation:
        output = alpha * image + beta
    where alpha controls contrast and beta controls brightness.

    Parameters:
        image (np.ndarray): Input image.
        brightness (int): Brightness offset (-100 to 100).
        contrast (int): Contrast multiplier (-100 to 100).

    Returns:
        np.ndarray: Adjusted image.
    """
    # Map contrast from [-100, 100] to [0.0, 3.0]
    alpha = 1.0 + contrast / 100.0
    beta = brightness

    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return adjusted


def morphological_operation(image, operation="close", kernel_size=3,
                            iterations=1):
    """
    Apply morphological operations for shape-based image processing.

    Operations:
        - 'erode': shrinks bright regions — removes small noise
        - 'dilate': expands bright regions — fills small holes
        - 'open': erosion → dilation — removes small bright spots
        - 'close': dilation → erosion — fills small dark holes
        - 'gradient': dilation - erosion — outlines object boundaries

    Parameters:
        image (np.ndarray): Binary or grayscale input image.
        operation (str): One of 'erode', 'dilate', 'open', 'close', 'gradient'.
        kernel_size (int): Size of the structuring element.
        iterations (int): Number of times to apply the operation.

    Returns:
        np.ndarray: Processed image.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )

    ops = {
        "erode": lambda: cv2.erode(image, kernel, iterations=iterations),
        "dilate": lambda: cv2.dilate(image, kernel, iterations=iterations),
        "open": lambda: cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel,
                                          iterations=iterations),
        "close": lambda: cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel,
                                           iterations=iterations),
        "gradient": lambda: cv2.morphologyEx(image, cv2.MORPH_GRADIENT,
                                              kernel, iterations=iterations),
    }

    if operation not in ops:
        raise ValueError(f"Unknown operation: '{operation}'. "
                         f"Choose from: {list(ops.keys())}")

    return ops[operation]()


def enhance_document(image, sharpen=True, denoise_strength=10):
    """
    Full document enhancement pipeline for scanned documents:
    1. Denoise to clean up scanning artifacts
    2. Apply CLAHE for contrast enhancement
    3. Optionally sharpen for crisper text
    4. Apply adaptive thresholding for a clean binary output

    Parameters:
        image (np.ndarray): Scanned document image (BGR or grayscale).
        sharpen (bool): Whether to apply sharpening.
        denoise_strength (int): Denoising filter strength.

    Returns:
        dict: {
            'denoised': noise-reduced image,
            'clahe': contrast-enhanced image,
            'sharpened': sharpened image (if sharpen=True),
            'binary': clean binary output
        }
    """
    is_color = len(image.shape) == 3

    denoised = denoise_image(image, denoise_strength)
    clahe_result = apply_clahe(denoised)

    results = {
        "denoised": denoised,
        "clahe": clahe_result,
    }

    if sharpen:
        sharpened = sharpen_image(clahe_result)
        results["sharpened"] = sharpened
        gray_for_thresh = (cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)
                           if is_color else sharpened)
    else:
        gray_for_thresh = (cv2.cvtColor(clahe_result, cv2.COLOR_BGR2GRAY)
                           if is_color else clahe_result)

    binary = adaptive_threshold(gray_for_thresh)
    # Clean up with morphological closing
    binary = morphological_operation(binary, "close", kernel_size=3)
    results["binary"] = binary

    return results
