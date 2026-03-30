"""
Test Suite for Document Scanner Pipeline
=========================================
Validates core functionality of each module: preprocessing, edge detection,
contour analysis, perspective transform, enhancement, and segmentation.

Usage:
    python -m tests.test_pipeline
    python tests/test_pipeline.py
"""

import sys
import os
import traceback
import numpy as np

# Ensure project root is in the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2


def create_test_image(height=400, width=600, channels=3):
    """Create a simple test image with known properties."""
    if channels == 3:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(image, (100, 80), (500, 320), (255, 255, 255), -1)
        cv2.circle(image, (300, 200), 50, (0, 0, 200), -1)
    else:
        image = np.zeros((height, width), dtype=np.uint8)
        cv2.rectangle(image, (100, 80), (500, 320), 255, -1)
    return image


def test_preprocessing():
    """Test preprocessing module functions."""
    from scanner.preprocessing import (
        resize_image, to_grayscale, to_hsv, to_lab,
        apply_gaussian_blur, apply_bilateral_filter,
        apply_median_blur, preprocess_image
    )

    image = create_test_image()

    # Test resize
    resized, scale = resize_image(image, max_dimension=300)
    assert max(resized.shape[:2]) <= 300, "Resize failed: image too large"
    assert 0 < scale <= 1, "Scale factor out of range"

    # Test color conversions
    gray = to_grayscale(image)
    assert len(gray.shape) == 2, "Grayscale should be 2D"

    hsv = to_hsv(image)
    assert hsv.shape == image.shape, "HSV shape mismatch"

    lab = to_lab(image)
    assert lab.shape == image.shape, "LAB shape mismatch"

    # Test blurs
    blurred_g = apply_gaussian_blur(gray)
    assert blurred_g.shape == gray.shape, "Gaussian blur shape mismatch"

    blurred_b = apply_bilateral_filter(image)
    assert blurred_b.shape == image.shape, "Bilateral filter shape mismatch"

    blurred_m = apply_median_blur(gray)
    assert blurred_m.shape == gray.shape, "Median blur shape mismatch"

    # Test full pipeline
    result = preprocess_image(image)
    assert "original" in result, "Missing 'original' in pipeline output"
    assert "grayscale" in result, "Missing 'grayscale' in pipeline output"
    assert "blurred" in result, "Missing 'blurred' in pipeline output"
    assert "scale" in result, "Missing 'scale' in pipeline output"

    print("  [PASS] Preprocessing module")


def test_edge_detection():
    """Test edge detection module functions."""
    from scanner.edge_detection import (
        canny_edge_detection, auto_canny,
        sobel_edge_detection, laplacian_edge_detection,
        detect_edges
    )

    image = create_test_image()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Test Canny
    canny = canny_edge_detection(gray)
    assert canny.shape == gray.shape, "Canny shape mismatch"
    assert canny.dtype == np.uint8, "Canny dtype should be uint8"

    # Test auto Canny
    auto = auto_canny(gray)
    assert auto.shape == gray.shape, "Auto Canny shape mismatch"

    # Test Sobel
    sobel = sobel_edge_detection(gray)
    assert "gradient_x" in sobel, "Missing gradient_x"
    assert "gradient_y" in sobel, "Missing gradient_y"
    assert "magnitude" in sobel, "Missing magnitude"

    # Test Laplacian
    lap = laplacian_edge_detection(gray)
    assert lap.shape == gray.shape, "Laplacian shape mismatch"

    # Test unified interface
    result = detect_edges(gray, method="canny")
    assert result.shape == gray.shape, "Unified detect_edges failed"

    print("  [PASS] Edge detection module")


def test_contour_analysis():
    """Test contour analysis module functions."""
    from scanner.contour_analysis import (
        find_contours, sort_contours_by_area,
        approximate_contour, draw_contours, get_contour_properties
    )

    # Create a binary image with known contours
    binary = np.zeros((400, 600), dtype=np.uint8)
    cv2.rectangle(binary, (100, 80), (500, 320), 255, 2)
    cv2.circle(binary, (300, 200), 50, 255, 2)

    contours = find_contours(binary)
    assert len(contours) > 0, "No contours found"

    sorted_c = sort_contours_by_area(contours)
    assert (cv2.contourArea(sorted_c[0]) >=
            cv2.contourArea(sorted_c[-1])), "Sorting failed"

    approx = approximate_contour(sorted_c[0])
    assert len(approx) > 0, "Approximation returned empty"

    props = get_contour_properties(sorted_c[0])
    assert "area" in props, "Missing area property"
    assert "perimeter" in props, "Missing perimeter property"
    assert "centroid" in props, "Missing centroid property"
    assert props["area"] > 0, "Area should be positive"

    color_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    drawn = draw_contours(color_img, contours)
    assert drawn.shape == color_img.shape, "Draw contours shape mismatch"

    print("  [PASS] Contour analysis module")


def test_perspective_transform():
    """Test perspective transform module functions."""
    from scanner.perspective_transform import (
        order_points, compute_output_dimensions, four_point_transform
    )

    # Create test image with a known quadrilateral
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    pts = np.array([[150, 50], [450, 80], [480, 350], [120, 320]])
    cv2.fillConvexPoly(image, pts, (255, 255, 255))

    # Test point ordering
    ordered = order_points(pts)
    assert ordered.shape == (4, 2), "Ordered points shape mismatch"
    # Top-left should have smallest sum
    sums = ordered.sum(axis=1)
    assert np.argmin(sums) == 0, "Top-left ordering incorrect"

    # Test dimension computation
    w, h = compute_output_dimensions(ordered)
    assert w > 0 and h > 0, "Dimensions should be positive"

    # Test transform
    warped = four_point_transform(image, pts)
    assert warped is not None, "Transform returned None"
    assert len(warped.shape) == 3, "Warped image should be 3D"

    print("  [PASS] Perspective transform module")


def test_enhancement():
    """Test image enhancement module functions."""
    from scanner.enhancement import (
        adaptive_threshold, otsu_threshold, apply_clahe,
        sharpen_image, denoise_image, adjust_brightness_contrast,
        morphological_operation, enhance_document
    )

    image = create_test_image()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Test adaptive threshold
    binary = adaptive_threshold(gray)
    assert binary.shape == gray.shape, "Adaptive threshold shape mismatch"
    assert set(np.unique(binary)).issubset({0, 255}), "Should be binary"

    # Test Otsu
    thresh_val, otsu_img = otsu_threshold(gray)
    assert 0 <= thresh_val <= 255, "Otsu threshold out of range"

    # Test CLAHE on color image
    clahe_color = apply_clahe(image)
    assert clahe_color.shape == image.shape, "CLAHE color shape mismatch"

    # Test CLAHE on grayscale
    clahe_gray = apply_clahe(gray)
    assert clahe_gray.shape == gray.shape, "CLAHE gray shape mismatch"

    # Test sharpen
    sharp = sharpen_image(image)
    assert sharp.shape == image.shape, "Sharpen shape mismatch"

    # Test denoise
    denoised = denoise_image(image)
    assert denoised.shape == image.shape, "Denoise shape mismatch"

    # Test brightness/contrast
    adjusted = adjust_brightness_contrast(image, brightness=20, contrast=30)
    assert adjusted.shape == image.shape, "Brightness/contrast shape mismatch"

    # Test morphological operations
    for op in ["erode", "dilate", "open", "close", "gradient"]:
        result = morphological_operation(gray, operation=op)
        assert result.shape == gray.shape, f"Morph {op} shape mismatch"

    # Test full pipeline
    enhanced = enhance_document(image)
    assert "denoised" in enhanced, "Missing denoised"
    assert "clahe" in enhanced, "Missing clahe"
    assert "binary" in enhanced, "Missing binary"

    print("  [PASS] Enhancement module")


def test_segmentation():
    """Test segmentation module functions."""
    from scanner.segmentation import (
        segment_by_color, watershed_segmentation,
        kmeans_color_quantization
    )

    # Create test image with colored regions
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.circle(image, (100, 150), 60, (255, 0, 0), -1)   # Blue
    cv2.rectangle(image, (200, 80), (350, 220), (0, 255, 0), -1)  # Green
    image[image.sum(axis=2) == 0] = [30, 30, 30]  # Dark background

    # Test color segmentation
    seg = segment_by_color(image, lower_hsv=(100, 50, 50),
                           upper_hsv=(130, 255, 255))
    assert "mask" in seg, "Missing mask"
    assert "segmented" in seg, "Missing segmented"
    assert seg["mask"].shape == image.shape[:2], "Mask shape mismatch"

    # Test watershed
    ws = watershed_segmentation(image)
    assert "markers" in ws, "Missing markers"
    assert "boundaries" in ws, "Missing boundaries"
    assert ws["boundaries"].shape == image.shape, "Boundary shape mismatch"

    # Test K-means quantization
    quant = kmeans_color_quantization(image, k=3)
    assert "quantized" in quant, "Missing quantized"
    assert "dominant_colors" in quant, "Missing dominant_colors"
    assert len(quant["dominant_colors"]) == 3, "Should have 3 clusters"
    assert quant["quantized"].shape == image.shape, "Quantized shape mismatch"

    print("  [PASS] Segmentation module")


def test_io_helpers():
    """Test I/O helper utilities."""
    from utils.io_helpers import (
        save_image, load_image, save_comparison_grid,
        generate_histogram, print_image_info
    )

    image = create_test_image()
    test_path = "output/test_io_temp.png"

    # Test save and load
    save_image(image, test_path)
    loaded = load_image(test_path)
    assert loaded.shape == image.shape, "Load/save shape mismatch"

    # Test comparison grid
    grid_path = save_comparison_grid(
        [image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)],
        ["Original", "Grayscale"],
        "output/test_grid_temp.png"
    )
    assert os.path.exists(grid_path), "Grid not saved"

    # Test histogram
    hist_path = generate_histogram(image, "output/test_hist_temp.png")
    assert os.path.exists(hist_path), "Histogram not saved"

    # Test image info (just ensure it doesn't crash)
    print_image_info(image, "Test Image")

    # Cleanup
    for f in [test_path, grid_path, hist_path]:
        if os.path.exists(f):
            os.remove(f)

    print("  [PASS] I/O helpers module")


def run_all_tests():
    """Run all unit tests and report results."""
    print("\n" + "=" * 60)
    print("  Document Scanner — Test Suite")
    print("=" * 60 + "\n")

    tests = [
        ("Preprocessing", test_preprocessing),
        ("Edge Detection", test_edge_detection),
        ("Contour Analysis", test_contour_analysis),
        ("Perspective Transform", test_perspective_transform),
        ("Enhancement", test_enhancement),
        ("Segmentation", test_segmentation),
        ("I/O Helpers", test_io_helpers),
    ]

    passed = 0
    failed = 0
    errors = []

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((name, str(e), traceback.format_exc()))

    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed "
          f"out of {passed + failed} tests")
    print(f"{'=' * 60}")

    if errors:
        print("\nFailed tests:")
        for name, error, tb in errors:
            print(f"\n  [{name}] {error}")
            print(f"  {tb}")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
