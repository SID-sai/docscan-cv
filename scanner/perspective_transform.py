"""
Perspective Transform Module
============================
Implements four-point perspective transformation to correct the viewpoint
of a detected document, producing a top-down (bird's-eye) view.

Key Concepts:
    - Homography: a 3×3 projective transformation matrix
    - Point ordering for consistent transformation
    - cv2.getPerspectiveTransform and cv2.warpPerspective
    - Computing output dimensions from corner coordinates
"""

import cv2
import numpy as np


def order_points(pts):
    """
    Order a set of 4 points in a consistent order:
    [top-left, top-right, bottom-right, bottom-left].

    The ordering algorithm:
    1. Sort by the sum (x + y): smallest sum → top-left, largest → bottom-right
    2. Sort by the difference (y - x): smallest → top-right, largest → bottom-left

    Parameters:
        pts (np.ndarray): Array of shape (4, 2) with unordered corner points.

    Returns:
        np.ndarray: Ordered points of shape (4, 2) as float32.
    """
    pts = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    # Sum of coordinates: top-left has smallest, bottom-right has largest
    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right

    # Difference of coordinates: top-right has smallest, bottom-left has largest
    d = np.diff(pts, axis=1).flatten()
    ordered[1] = pts[np.argmin(d)]  # top-right
    ordered[3] = pts[np.argmax(d)]  # bottom-left

    return ordered


def compute_output_dimensions(ordered_pts):
    """
    Compute the width and height of the output image based on the
    maximum distances between ordered corner points.

    Width  = max(distance(TL, TR), distance(BL, BR))
    Height = max(distance(TL, BL), distance(TR, BR))

    Parameters:
        ordered_pts (np.ndarray): Ordered points [TL, TR, BR, BL].

    Returns:
        tuple: (width, height) in pixels.
    """
    tl, tr, br, bl = ordered_pts

    # Width: max of top edge and bottom edge
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    width = int(max(width_top, width_bottom))

    # Height: max of left edge and right edge
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    height = int(max(height_left, height_right))

    return width, height


def four_point_transform(image, pts):
    """
    Apply a perspective transformation to extract a rectangular region
    defined by four corner points, producing a top-down view.

    Steps:
    1. Order the input points consistently
    2. Compute the output image dimensions
    3. Define destination points as a rectangle
    4. Compute the 3×3 perspective transformation matrix
    5. Warp the image using the transformation matrix

    Parameters:
        image (np.ndarray): Input image (BGR or grayscale).
        pts (np.ndarray): Four corner points of the region to extract,
                          shape (4, 2) or (4, 1, 2).

    Returns:
        np.ndarray: Perspective-corrected (warped) image.
    """
    ordered = order_points(pts)
    width, height = compute_output_dimensions(ordered)

    # Destination points form a perfect rectangle
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)

    # Compute the perspective transformation matrix (3x3 homography)
    matrix = cv2.getPerspectiveTransform(ordered, dst)

    # Apply the warp
    warped = cv2.warpPerspective(image, matrix, (width, height))
    return warped
