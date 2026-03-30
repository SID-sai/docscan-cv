"""
Image Segmentation Module
=========================
Implements region-based segmentation techniques to partition images
into meaningful regions based on color, intensity, or spatial properties.

Techniques implemented:
    - Color-based segmentation using HSV thresholding
    - Watershed segmentation for overlapping object separation
    - K-means color clustering for dominant color extraction

Key Concepts:
    - HSV color space for intuitive color selection
    - Marker-based watershed algorithm
    - Distance transform for seed generation
    - Color quantization via clustering
"""

import cv2
import numpy as np


def segment_by_color(image, lower_hsv=None, upper_hsv=None):
    """
    Segment an image based on HSV color range thresholding.

    The image is converted to HSV color space, where colors are more
    intuitively defined by Hue (color type), Saturation (purity),
    and Value (brightness). A binary mask is created for pixels
    falling within the specified range.

    Parameters:
        image (np.ndarray): Input BGR image.
        lower_hsv (tuple): Lower HSV bound (H, S, V). Default: blue range.
        upper_hsv (tuple): Upper HSV bound (H, S, V). Default: blue range.

    Returns:
        dict: {
            'mask': binary mask of segmented region,
            'segmented': masked color image,
            'hsv': HSV representation of input
        }
    """
    if lower_hsv is None:
        lower_hsv = np.array([100, 50, 50])
    else:
        lower_hsv = np.array(lower_hsv)

    if upper_hsv is None:
        upper_hsv = np.array([130, 255, 255])
    else:
        upper_hsv = np.array(upper_hsv)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # Apply morphological operations to clean the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    segmented = cv2.bitwise_and(image, image, mask=mask)

    return {
        "mask": mask,
        "segmented": segmented,
        "hsv": hsv,
    }


def watershed_segmentation(image):
    """
    Apply marker-based watershed segmentation to separate touching objects.

    The watershed algorithm treats the image as a topographic surface
    and floods it from marked seed points. Boundaries form where
    different flood regions meet.

    Pipeline:
    1. Convert to grayscale and apply Otsu's thresholding
    2. Morphological opening to remove noise
    3. Dilate to find the sure background region
    4. Distance transform → threshold to find sure foreground seeds
    5. Mark unknown regions (background - foreground)
    6. Apply watershed to label connected regions
    7. Visualize boundaries on the original image

    Parameters:
        image (np.ndarray): Input BGR image.

    Returns:
        dict: {
            'markers': labeled region map from watershed,
            'boundaries': original image with red boundaries drawn,
            'binary': Otsu binary image used as input,
            'distance': distance transform visualization
        }
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological opening to remove small noise
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # Sure background: dilated version of the opening
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Sure foreground: distance transform → threshold
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        dist_transform, 0.5 * dist_transform.max(), 255, 0
    )
    sure_fg = np.uint8(sure_fg)

    # Unknown region = sure_bg - sure_fg
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label markers: connected components on the sure foreground
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1  # so background is 1, not 0
    markers[unknown == 255] = 0  # mark unknown as 0

    # Apply watershed
    markers = cv2.watershed(image, markers)

    # Draw boundaries (where markers == -1) in red
    boundary_image = image.copy()
    boundary_image[markers == -1] = [0, 0, 255]

    # Normalize distance transform for visualization
    dist_vis = cv2.normalize(dist_transform, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)

    return {
        "markers": markers,
        "boundaries": boundary_image,
        "binary": binary,
        "distance": dist_vis,
    }


def kmeans_color_quantization(image, k=5):
    """
    Reduce the number of colors in an image using K-means clustering.
    This is useful for finding dominant colors and simplifying the image
    for further analysis.

    Steps:
    1. Reshape image pixels into a flat array of (R, G, B) vectors
    2. Run K-means clustering to find k cluster centers
    3. Replace each pixel with its nearest cluster center color
    4. Reshape back to original image dimensions

    Parameters:
        image (np.ndarray): Input BGR image.
        k (int): Number of color clusters.

    Returns:
        dict: {
            'quantized': color-quantized image,
            'centers': cluster center colors (BGR),
            'labels': cluster assignment for each pixel,
            'dominant_colors': sorted list of (percentage, bgr_color)
        }
    """
    # Reshape to (N, 3) float32 for K-means
    pixels = image.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                100, 0.2)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )

    # Quantize: replace each pixel with its center color
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()]
    quantized = quantized.reshape(image.shape)

    # Compute dominant colors by percentage
    total_pixels = len(labels)
    unique, counts = np.unique(labels, return_counts=True)
    dominant = []
    for idx, count in zip(unique, counts):
        percentage = round(count / total_pixels * 100, 1)
        color = tuple(int(c) for c in centers[idx])
        dominant.append((percentage, color))
    dominant.sort(reverse=True)

    return {
        "quantized": quantized,
        "centers": centers,
        "labels": labels,
        "dominant_colors": dominant,
    }
