"""
Sample Image Generator
======================
Creates synthetic test images for demonstrating the document scanner
pipeline without requiring external image files. Useful for testing
and evaluation purposes.

Usage:
    python generate_samples.py
"""

import os
import cv2
import numpy as np


def create_document_on_background(output_path="samples/document_sample.png"):
    """
    Generate a synthetic image of a white document (slightly rotated)
    placed on a dark textured background. This simulates a photograph
    of a document on a desk — the typical input for document scanning.
    """
    # Create a textured background
    height, width = 800, 1000
    background = np.random.randint(40, 80, (height, width, 3), dtype=np.uint8)
    # Add some gradient to the background
    for i in range(height):
        background[i] = (background[i].astype(np.float32) *
                         (0.7 + 0.3 * i / height)).astype(np.uint8)

    # Create the document (white rectangle with text-like lines)
    doc_h, doc_w = 500, 350
    document = np.ones((doc_h, doc_w, 3), dtype=np.uint8) * 240

    # Add "text" lines to the document
    np.random.seed(42)
    y_pos = 40
    for _ in range(18):
        line_width = np.random.randint(150, doc_w - 40)
        thickness = np.random.choice([1, 2])
        cv2.line(document, (30, y_pos), (30 + line_width, y_pos),
                 (50, 50, 50), thickness)
        y_pos += np.random.randint(18, 28)

    # Add a "title" at the top
    cv2.rectangle(document, (30, 10), (200, 25), (30, 30, 30), -1)

    # Add a border to the document
    cv2.rectangle(document, (0, 0), (doc_w - 1, doc_h - 1),
                  (180, 180, 180), 2)

    # Define source quadrilateral (corners of the document image)
    src_pts = np.array([
        [0, 0],
        [doc_w - 1, 0],
        [doc_w - 1, doc_h - 1],
        [0, doc_h - 1]
    ], dtype=np.float32)

    # Define destination quadrilateral (where doc will appear, with perspective)
    dst_pts = np.array([
        [180, 80],
        [720, 120],
        [680, 680],
        [220, 700]
    ], dtype=np.float32)

    # Compute perspective transform and warp document onto background
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(document, matrix, (width, height))

    # Create a mask for the warped document region
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)

    # Blend document onto background
    result = background.copy()
    result[mask == 255] = warped_doc[mask == 255]

    # Add slight shadow
    shadow_mask = cv2.GaussianBlur(mask, (21, 21), 0)
    shadow = np.zeros_like(background)
    for c in range(3):
        result[:, :, c] = np.where(
            (shadow_mask > 0) & (mask == 0),
            (result[:, :, c].astype(np.float32) *
             (1 - shadow_mask.astype(np.float32) / 255 * 0.3)).astype(np.uint8),
            result[:, :, c]
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, result)
    print(f"[+] Created document sample: {output_path}")
    return output_path


def create_shapes_image(output_path="samples/shapes_sample.png"):
    """
    Generate an image with geometric shapes for testing contour detection,
    edge detection, and segmentation algorithms.
    """
    height, width = 600, 800
    image = np.ones((height, width, 3), dtype=np.uint8) * 30

    # Draw colored shapes
    # Red circle
    cv2.circle(image, (200, 200), 80, (0, 0, 220), -1)
    cv2.circle(image, (200, 200), 80, (0, 0, 180), 3)

    # Green rectangle
    cv2.rectangle(image, (380, 120), (550, 280), (0, 200, 0), -1)
    cv2.rectangle(image, (380, 120), (550, 280), (0, 160, 0), 3)

    # Blue triangle
    triangle = np.array([[650, 120], [560, 280], [740, 280]], dtype=np.int32)
    cv2.fillPoly(image, [triangle], (220, 100, 0))
    cv2.polylines(image, [triangle], True, (180, 80, 0), 3)

    # Yellow ellipse
    cv2.ellipse(image, (200, 450), (100, 60), 30, 0, 360, (0, 220, 220), -1)
    cv2.ellipse(image, (200, 450), (100, 60), 30, 0, 360, (0, 180, 180), 3)

    # Cyan pentagon
    angle = np.linspace(0, 2 * np.pi, 6)[:-1] - np.pi / 2
    cx, cy, r = 470, 420, 80
    pentagon = np.array([(int(cx + r * np.cos(a)), int(cy + r * np.sin(a)))
                         for a in angle], dtype=np.int32)
    cv2.fillPoly(image, [pentagon], (200, 200, 0))
    cv2.polylines(image, [pentagon], True, (160, 160, 0), 3)

    # Magenta star (overlapping triangles)
    star_cx, star_cy, star_r = 670, 430, 70
    points_outer = [(int(star_cx + star_r * np.cos(a)),
                     int(star_cy + star_r * np.sin(a)))
                    for a in np.linspace(-np.pi / 2, 3 * np.pi / 2, 6)[:-1]]
    points_inner = [(int(star_cx + star_r * 0.4 * np.cos(a)),
                     int(star_cy + star_r * 0.4 * np.sin(a)))
                    for a in np.linspace(-np.pi / 2 + np.pi / 5,
                                         3 * np.pi / 2 + np.pi / 5, 6)[:-1]]
    star_pts = []
    for o, i in zip(points_outer, points_inner):
        star_pts.extend([o, i])
    star_pts = np.array(star_pts, dtype=np.int32)
    cv2.fillPoly(image, [star_pts], (200, 0, 200))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"[+] Created shapes sample: {output_path}")
    return output_path


def create_noisy_image(output_path="samples/noisy_sample.png"):
    """
    Generate an image with various types of noise for testing
    denoising and enhancement algorithms.
    """
    height, width = 500, 700
    # Create a gradient base image
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            image[i, j] = [
                int(50 + 150 * j / width),
                int(100 + 100 * i / height),
                int(200 - 100 * j / width),
            ]

    # Draw some shapes for structure
    cv2.rectangle(image, (100, 100), (300, 250), (255, 255, 255), -1)
    cv2.circle(image, (500, 250), 100, (0, 0, 0), -1)
    cv2.putText(image, "NOISY", (150, 200), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 0, 0), 3)

    # Add Gaussian noise
    noise = np.random.normal(0, 25, image.shape).astype(np.int16)
    noisy = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add salt and pepper noise
    sp_mask = np.random.random(image.shape[:2])
    noisy[sp_mask < 0.01] = 0
    noisy[sp_mask > 0.99] = 255

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, noisy)
    print(f"[+] Created noisy sample: {output_path}")
    return output_path


def create_low_contrast_image(output_path="samples/low_contrast_sample.png"):
    """
    Generate a low-contrast image for testing CLAHE and histogram
    equalization algorithms.
    """
    height, width = 500, 700
    # Create a low-contrast scene (values clustered around 100-150)
    image = np.random.randint(90, 160, (height, width, 3), dtype=np.uint8)

    # Add some subtle shapes that are hard to see
    cv2.circle(image, (200, 250), 100, (130, 130, 130), -1)
    cv2.rectangle(image, (400, 150), (600, 350), (110, 110, 110), -1)
    cv2.putText(image, "LOW CONTRAST", (150, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (140, 140, 140), 2)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"[+] Created low contrast sample: {output_path}")
    return output_path


if __name__ == "__main__":
    print("Generating sample images for testing...\n")
    create_document_on_background()
    create_shapes_image()
    create_noisy_image()
    create_low_contrast_image()
    print("\nAll sample images generated in the 'samples/' directory.")
    print("Use these with main.py to test the scanner pipeline.")
