"""
Contour Analysis Module
=======================
Provides methods to find, filter, approximate, and analyze contours
in edge-detected images. Contour analysis is critical for identifying
document boundaries in the scanning pipeline.

Key Concepts:
    - Contour retrieval modes (external vs. all)
    - Contour approximation (Douglas-Peucker algorithm)
    - Convex hull computation
    - Geometric properties: area, perimeter, bounding rectangle, aspect ratio
"""

import cv2
import numpy as np


def find_contours(edge_image, mode=cv2.RETR_EXTERNAL,
                  method=cv2.CHAIN_APPROX_SIMPLE):
    """
    Find contours in a binary or edge-detected image.

    Parameters:
        edge_image (np.ndarray): Binary/edge image (single channel, uint8).
        mode (int): Contour retrieval mode.
            - RETR_EXTERNAL: only outermost contours
            - RETR_LIST: all contours without hierarchy
            - RETR_TREE: full hierarchy
        method (int): Contour approximation method.
            - CHAIN_APPROX_SIMPLE: compress segments to endpoints
            - CHAIN_APPROX_NONE: store all boundary points

    Returns:
        list: List of contours, each as an ndarray of shape (N, 1, 2).
    """
    contours, _ = cv2.findContours(edge_image, mode, method)
    return contours


def sort_contours_by_area(contours, descending=True):
    """
    Sort contours by their enclosed area.

    Parameters:
        contours (list): List of contour arrays.
        descending (bool): If True, largest contours come first.

    Returns:
        list: Sorted contour list.
    """
    return sorted(contours, key=cv2.contourArea, reverse=descending)


def approximate_contour(contour, epsilon_factor=0.02):
    """
    Approximate a contour using the Douglas-Peucker algorithm.
    This reduces the number of vertices while preserving the overall shape.
    A document boundary should approximate to a 4-point polygon (quadrilateral).

    Parameters:
        contour (np.ndarray): Input contour.
        epsilon_factor (float): Approximation accuracy as a fraction of
                                 the contour's arc length. Smaller values
                                 give tighter approximations.

    Returns:
        np.ndarray: Approximated contour with fewer vertices.
    """
    perimeter = cv2.arcLength(contour, closed=True)
    epsilon = epsilon_factor * perimeter
    return cv2.approxPolyDP(contour, epsilon, closed=True)


def find_document_contour(edge_image, min_area_ratio=0.1):
    """
    Attempt to locate a rectangular document contour in an edge image.

    Strategy:
    1. Find all external contours
    2. Sort by area (largest first)
    3. Approximate each contour
    4. Return the first contour that approximates to exactly 4 vertices
       and whose area exceeds a minimum fraction of the image area

    Parameters:
        edge_image (np.ndarray): Binary/edge image.
        min_area_ratio (float): Minimum contour area as a fraction of
                                 the total image area.

    Returns:
        np.ndarray or None: 4-point contour of the detected document,
                             or None if no suitable contour is found.
    """
    image_area = edge_image.shape[0] * edge_image.shape[1]
    min_area = image_area * min_area_ratio

    contours = find_contours(edge_image)
    contours = sort_contours_by_area(contours)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        approx = approximate_contour(contour)
        if len(approx) == 4:
            return approx

    return None


def draw_contours(image, contours, color=(0, 255, 0), thickness=2):
    """
    Draw contours on a copy of the input image for visualization.

    Parameters:
        image (np.ndarray): BGR image to draw on.
        contours (list): Contours to draw.
        color (tuple): BGR color for the contour lines.
        thickness (int): Line thickness in pixels.

    Returns:
        np.ndarray: Image with contours drawn.
    """
    output = image.copy()
    cv2.drawContours(output, contours, -1, color, thickness)
    return output


def get_contour_properties(contour):
    """
    Compute geometric properties of a single contour.

    Properties extracted:
        - area: enclosed area in pixels²
        - perimeter: arc length in pixels
        - bounding_rect: (x, y, w, h) bounding rectangle
        - aspect_ratio: width / height of bounding rectangle
        - extent: contour area / bounding rectangle area
        - solidity: contour area / convex hull area
        - centroid: (cx, cy) center of mass
        - vertices: number of vertices after approximation

    Parameters:
        contour (np.ndarray): Input contour.

    Returns:
        dict: Dictionary of computed properties.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h > 0 else 0
    rect_area = w * h
    extent = area / rect_area if rect_area > 0 else 0

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    moments = cv2.moments(contour)
    cx = int(moments["m10"] / moments["m00"]) if moments["m00"] != 0 else 0
    cy = int(moments["m01"] / moments["m00"]) if moments["m00"] != 0 else 0

    approx = approximate_contour(contour)

    return {
        "area": area,
        "perimeter": perimeter,
        "bounding_rect": (x, y, w, h),
        "aspect_ratio": round(aspect_ratio, 3),
        "extent": round(extent, 3),
        "solidity": round(solidity, 3),
        "centroid": (cx, cy),
        "vertices": len(approx),
    }
