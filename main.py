#!/usr/bin/env python3
"""
DocScan CV — Document Scanner & Image Analysis CLI Tool
=======================================================
A command-line computer vision toolkit for document scanning, image
enhancement, edge detection, feature analysis, and segmentation.

Demonstrates core computer vision concepts:
    - Image preprocessing & color space conversion
    - Edge detection (Canny, Sobel, Laplacian)
    - Contour detection & geometric analysis
    - Perspective transformation (homography)
    - Adaptive thresholding & Otsu's method
    - CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Morphological operations
    - Image segmentation (color-based, watershed, K-means)
    - Feature detection (ORB)
    - Histogram analysis

Usage:
    python main.py scan <image>           Scan & extract a document
    python main.py enhance <image>        Enhance image quality
    python main.py edges <image>          Detect and visualize edges
    python main.py segment <image>        Segment image regions
    python main.py analyze <image>        Full image analysis
    python main.py features <image>       Detect ORB features
    python main.py batch <directory>      Process multiple images
    python main.py demo                   Run full demo with samples
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from scanner.preprocessing import preprocess_image, resize_image, to_grayscale
from scanner.edge_detection import (
    detect_edges, canny_edge_detection, sobel_edge_detection,
    laplacian_edge_detection, auto_canny
)
from scanner.contour_analysis import (
    find_document_contour, find_contours, sort_contours_by_area,
    draw_contours, get_contour_properties
)
from scanner.perspective_transform import four_point_transform
from scanner.enhancement import (
    enhance_document, apply_clahe, adaptive_threshold,
    otsu_threshold, sharpen_image, denoise_image,
    adjust_brightness_contrast, morphological_operation
)
from scanner.segmentation import (
    segment_by_color, watershed_segmentation, kmeans_color_quantization
)
from utils.io_helpers import (
    load_image, save_image, create_output_dir,
    save_comparison_grid, generate_histogram, print_image_info
)


# ─── COMMAND HANDLERS ────────────────────────────────────────────────


def cmd_scan(args):
    """
    Document scanning pipeline:
    1. Load and preprocess (resize, grayscale, blur)
    2. Detect edges with auto-Canny
    3. Find the largest quadrilateral contour (document boundary)
    4. Apply perspective transform for a top-down view
    5. Enhance the scanned output (CLAHE, thresholding)
    6. Save all intermediate and final results
    """
    print("\n[DocScan] Starting document scanning pipeline...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)
    print_image_info(image, "Input Image")

    # Step 1: Preprocess
    print("[1/5] Preprocessing image...")
    preprocessed = preprocess_image(image, max_dim=800)
    resized = preprocessed["original"]
    gray = preprocessed["grayscale"]
    blurred = preprocessed["blurred"]

    # Step 2: Edge detection
    print("[2/5] Detecting edges (auto-Canny)...")
    edges = auto_canny(blurred)
    # Dilate edges to close gaps
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    # Step 3: Find document contour
    print("[3/5] Finding document contour...")
    doc_contour = find_document_contour(edges)

    images_to_save = [resized, gray, edges]
    titles = ["Original (resized)", "Grayscale", "Edge Detection"]

    if doc_contour is not None:
        print(f"      Document contour found with {len(doc_contour)} vertices")
        contour_img = draw_contours(resized, [doc_contour],
                                    color=(0, 255, 0), thickness=3)
        images_to_save.append(contour_img)
        titles.append("Detected Contour")

        # Step 4: Perspective transform
        print("[4/5] Applying perspective transform...")
        warped = four_point_transform(resized, doc_contour.reshape(4, 2))
        images_to_save.append(warped)
        titles.append("Perspective Corrected")

        # Step 5: Enhance
        print("[5/5] Enhancing scanned document...")
        enhanced = enhance_document(warped)
        images_to_save.append(enhanced["clahe"])
        titles.append("CLAHE Enhanced")
        images_to_save.append(enhanced["binary"])
        titles.append("Binary Output")

        save_image(warped, os.path.join(output_dir, "scanned_document.png"))
        save_image(enhanced["binary"],
                   os.path.join(output_dir, "scanned_binary.png"))
        save_image(enhanced["clahe"],
                   os.path.join(output_dir, "scanned_enhanced.png"))
    else:
        print("      [!] No document contour detected.")
        print("      Applying enhancement to full image instead...")
        enhanced = enhance_document(resized)
        images_to_save.append(enhanced["clahe"])
        titles.append("CLAHE Enhanced")
        images_to_save.append(enhanced["binary"])
        titles.append("Binary Output")

    # Save comparison grid
    grid_path = os.path.join(output_dir, "scan_pipeline.png")
    save_comparison_grid(images_to_save, titles, grid_path)
    print(f"\n[✓] Pipeline results saved to: {output_dir}/")
    print(f"    Comparison grid: {grid_path}")


def cmd_enhance(args):
    """
    Image enhancement pipeline demonstrating multiple techniques.
    """
    print("\n[DocScan] Starting image enhancement...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)
    print_image_info(image, "Input Image")

    resized, _ = resize_image(image, 800)
    gray = to_grayscale(resized)

    images = [resized]
    titles = ["Original"]

    # CLAHE
    print("[1/6] Applying CLAHE...")
    clahe_result = apply_clahe(resized)
    images.append(clahe_result)
    titles.append("CLAHE")
    save_image(clahe_result, os.path.join(output_dir, "enhanced_clahe.png"))

    # Denoising
    print("[2/6] Denoising...")
    denoised = denoise_image(resized)
    images.append(denoised)
    titles.append("Denoised (NLM)")
    save_image(denoised, os.path.join(output_dir, "enhanced_denoised.png"))

    # Sharpening
    print("[3/6] Sharpening...")
    sharpened = sharpen_image(resized)
    images.append(sharpened)
    titles.append("Sharpened")
    save_image(sharpened, os.path.join(output_dir, "enhanced_sharpened.png"))

    # Adaptive threshold
    print("[4/6] Adaptive thresholding...")
    binary_adaptive = adaptive_threshold(gray)
    images.append(binary_adaptive)
    titles.append("Adaptive Threshold")
    save_image(binary_adaptive,
               os.path.join(output_dir, "enhanced_adaptive.png"))

    # Otsu threshold
    print("[5/6] Otsu's thresholding...")
    thresh_val, binary_otsu = otsu_threshold(gray)
    images.append(binary_otsu)
    titles.append(f"Otsu (T={thresh_val:.0f})")
    save_image(binary_otsu, os.path.join(output_dir, "enhanced_otsu.png"))

    # Morphological gradient
    print("[6/6] Morphological gradient...")
    morph_grad = morphological_operation(gray, "gradient", kernel_size=3)
    images.append(morph_grad)
    titles.append("Morph. Gradient")
    save_image(morph_grad, os.path.join(output_dir, "enhanced_morph.png"))

    # Save comparison grid
    grid_path = os.path.join(output_dir, "enhancement_comparison.png")
    save_comparison_grid(images, titles, grid_path)

    # Generate histogram
    hist_path = os.path.join(output_dir, "histogram.png")
    generate_histogram(resized, hist_path, "Original Image Histogram")

    hist_clahe_path = os.path.join(output_dir, "histogram_clahe.png")
    generate_histogram(clahe_result, hist_clahe_path,
                       "CLAHE Enhanced Histogram")

    print(f"\n[✓] Enhancement results saved to: {output_dir}/")


def cmd_edges(args):
    """
    Compare multiple edge detection algorithms.
    """
    print("\n[DocScan] Running edge detection comparison...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)

    resized, _ = resize_image(image, 800)
    gray = to_grayscale(resized)

    images = [resized]
    titles = ["Original"]

    # Canny
    print("[1/4] Canny edge detection...")
    canny = canny_edge_detection(gray)
    images.append(canny)
    titles.append("Canny")
    save_image(canny, os.path.join(output_dir, "edges_canny.png"))

    # Auto Canny
    print("[2/4] Auto-Canny edge detection...")
    auto = auto_canny(gray)
    images.append(auto)
    titles.append("Auto-Canny")
    save_image(auto, os.path.join(output_dir, "edges_auto_canny.png"))

    # Sobel
    print("[3/4] Sobel edge detection...")
    sobel = sobel_edge_detection(gray)
    images.append(sobel["gradient_x"])
    titles.append("Sobel X")
    images.append(sobel["gradient_y"])
    titles.append("Sobel Y")
    images.append(sobel["magnitude"])
    titles.append("Sobel Magnitude")
    save_image(sobel["magnitude"],
               os.path.join(output_dir, "edges_sobel.png"))

    # Laplacian
    print("[4/4] Laplacian edge detection...")
    lap = laplacian_edge_detection(gray)
    images.append(lap)
    titles.append("Laplacian")
    save_image(lap, os.path.join(output_dir, "edges_laplacian.png"))

    grid_path = os.path.join(output_dir, "edges_comparison.png")
    save_comparison_grid(images, titles, grid_path, cols=4)

    print(f"\n[✓] Edge detection results saved to: {output_dir}/")


def cmd_segment(args):
    """
    Demonstrate image segmentation techniques.
    """
    print("\n[DocScan] Running image segmentation...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)

    resized, _ = resize_image(image, 800)

    images = [resized]
    titles = ["Original"]

    # Watershed segmentation
    print("[1/3] Watershed segmentation...")
    ws = watershed_segmentation(resized)
    images.append(ws["binary"])
    titles.append("Otsu Binary")
    images.append(ws["distance"])
    titles.append("Distance Transform")
    images.append(ws["boundaries"])
    titles.append("Watershed Boundaries")
    save_image(ws["boundaries"],
               os.path.join(output_dir, "seg_watershed.png"))

    # K-means color quantization
    print("[2/3] K-means color quantization...")
    for k in [3, 5, 8]:
        quant = kmeans_color_quantization(resized, k=k)
        images.append(quant["quantized"])
        titles.append(f"K-means (k={k})")
        save_image(quant["quantized"],
                   os.path.join(output_dir, f"seg_kmeans_k{k}.png"))

    # Print dominant colors for k=5
    quant_5 = kmeans_color_quantization(resized, k=5)
    print("\n    Dominant colors (k=5):")
    for pct, color in quant_5["dominant_colors"]:
        print(f"      BGR{color}: {pct}%")

    # Color segmentation (demo with different hue ranges)
    print("[3/3] Color-based segmentation (HSV)...")
    # Try to segment blue-ish regions
    seg = segment_by_color(resized)
    images.append(seg["mask"])
    titles.append("Color Mask (Blue)")
    images.append(seg["segmented"])
    titles.append("Segmented (Blue)")

    grid_path = os.path.join(output_dir, "segmentation_comparison.png")
    save_comparison_grid(images, titles, grid_path, cols=4)

    print(f"\n[✓] Segmentation results saved to: {output_dir}/")


def cmd_features(args):
    """
    Detect and visualize ORB (Oriented FAST and Rotated BRIEF) features.
    """
    print("\n[DocScan] Detecting ORB features...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)

    resized, _ = resize_image(image, 800)
    gray = to_grayscale(resized)

    max_features = getattr(args, 'max_features', 500)

    # Create ORB detector
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    print(f"    Detected {len(keypoints)} keypoints")

    # Draw keypoints
    kp_image = cv2.drawKeypoints(
        resized, keypoints, None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # Draw keypoints with size circles
    kp_simple = cv2.drawKeypoints(
        resized, keypoints, None,
        color=(0, 0, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
    )

    images = [resized, kp_simple, kp_image]
    titles = ["Original", f"ORB Keypoints ({len(keypoints)})",
              "ORB with Orientation"]

    # Harris corner detection for comparison
    print("    Running Harris corner detection...")
    harris = cv2.cornerHarris(gray.astype(np.float32), 2, 3, 0.04)
    harris = cv2.dilate(harris, None)
    harris_img = resized.copy()
    harris_img[harris > 0.01 * harris.max()] = [0, 0, 255]
    images.append(harris_img)
    titles.append("Harris Corners")

    # Print keypoint statistics
    if len(keypoints) > 0:
        sizes = [kp.size for kp in keypoints]
        responses = [kp.response for kp in keypoints]
        print(f"    Keypoint size range: {min(sizes):.1f} - {max(sizes):.1f}")
        print(f"    Response range: {min(responses):.4f} - "
              f"{max(responses):.4f}")

        if descriptors is not None:
            print(f"    Descriptor shape: {descriptors.shape}")

    save_image(kp_image, os.path.join(output_dir, "features_orb.png"))
    save_image(harris_img, os.path.join(output_dir, "features_harris.png"))

    grid_path = os.path.join(output_dir, "features_comparison.png")
    save_comparison_grid(images, titles, grid_path, cols=2)

    print(f"\n[✓] Feature detection results saved to: {output_dir}/")


def cmd_analyze(args):
    """
    Full image analysis: properties, histogram, edges, contours, features.
    """
    print("\n[DocScan] Running full image analysis...")
    output_dir = create_output_dir(args.output)
    image = load_image(args.input)

    resized, scale = resize_image(image, 800)
    gray = to_grayscale(resized)

    # Print detailed info
    print_image_info(resized, "Image")

    # Histogram
    print("[1/4] Generating histograms...")
    generate_histogram(resized, os.path.join(output_dir, "analysis_hist.png"),
                       "Color Histogram")
    generate_histogram(gray,
                       os.path.join(output_dir, "analysis_hist_gray.png"),
                       "Grayscale Histogram")

    # Edge detection
    print("[2/4] Edge detection analysis...")
    edges = auto_canny(gray)

    # Contour analysis
    print("[3/4] Contour analysis...")
    contours = find_contours(edges)
    contours = sort_contours_by_area(contours)
    contour_img = draw_contours(resized, contours[:20],
                                color=(0, 255, 0), thickness=2)

    print(f"    Total contours found: {len(contours)}")
    if len(contours) > 0:
        print(f"\n    Top 5 contours by area:")
        for i, c in enumerate(contours[:5]):
            props = get_contour_properties(c)
            print(f"      #{i+1}: area={props['area']:.0f}, "
                  f"perimeter={props['perimeter']:.0f}, "
                  f"vertices={props['vertices']}, "
                  f"aspect_ratio={props['aspect_ratio']}")

    # Feature detection
    print("[4/4] Feature detection...")
    orb = cv2.ORB_create(nfeatures=500)
    keypoints, _ = orb.detectAndCompute(gray, None)
    kp_img = cv2.drawKeypoints(resized, keypoints, None,
                                color=(0, 255, 0),
                                flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)

    # Dominant colors
    quant = kmeans_color_quantization(resized, k=5)
    print(f"\n    Dominant colors:")
    for pct, color in quant["dominant_colors"]:
        print(f"      BGR{color}: {pct}%")

    # Save results
    images = [resized, edges, contour_img, kp_img,
              quant["quantized"]]
    titles = ["Original", "Auto-Canny Edges",
              f"Top 20 Contours ({len(contours)} total)",
              f"ORB Features ({len(keypoints)})",
              "Color Quantization (k=5)"]

    grid_path = os.path.join(output_dir, "full_analysis.png")
    save_comparison_grid(images, titles, grid_path, cols=3)

    save_image(contour_img, os.path.join(output_dir, "analysis_contours.png"))
    save_image(kp_img, os.path.join(output_dir, "analysis_features.png"))

    print(f"\n[✓] Full analysis saved to: {output_dir}/")


def cmd_batch(args):
    """
    Process all images in a directory through the scan pipeline.
    """
    print(f"\n[DocScan] Batch processing directory: {args.input_dir}")
    output_dir = create_output_dir(args.output)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    image_files = [
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in extensions
    ]

    if not image_files:
        print("[!] No image files found in the directory.")
        return

    print(f"    Found {len(image_files)} images\n")

    for i, filename in enumerate(sorted(image_files), 1):
        filepath = os.path.join(args.input_dir, filename)
        name = os.path.splitext(filename)[0]
        file_output = os.path.join(output_dir, name)

        print(f"  [{i}/{len(image_files)}] Processing: {filename}")
        try:
            image = load_image(filepath)
            resized, _ = resize_image(image, 800)

            # Quick pipeline: enhance + edge detect
            enhanced = enhance_document(resized)
            edges = auto_canny(to_grayscale(resized))

            os.makedirs(file_output, exist_ok=True)
            save_image(enhanced["clahe"],
                       os.path.join(file_output, "enhanced.png"))
            save_image(enhanced["binary"],
                       os.path.join(file_output, "binary.png"))
            save_image(edges,
                       os.path.join(file_output, "edges.png"))

            images = [resized, edges, enhanced["clahe"], enhanced["binary"]]
            titles = ["Original", "Edges", "Enhanced", "Binary"]
            save_comparison_grid(
                images, titles,
                os.path.join(file_output, "summary.png"), cols=4
            )
            print(f"           → Saved to: {file_output}/")

        except Exception as e:
            print(f"           [!] Error: {e}")

    print(f"\n[✓] Batch processing complete. Results in: {output_dir}/")


def cmd_demo(args):
    """
    Run the full demonstration pipeline using generated sample images.
    """
    print("\n" + "=" * 60)
    print("  DocScan CV — Full Demonstration")
    print("=" * 60)

    # Generate sample images
    print("\n[Step 1] Generating sample images...")
    from generate_samples import (
        create_document_on_background, create_shapes_image,
        create_noisy_image, create_low_contrast_image
    )
    create_document_on_background()
    create_shapes_image()
    create_noisy_image()
    create_low_contrast_image()

    output_dir = create_output_dir(args.output)

    # Demo 1: Document scanning
    print("\n" + "-" * 50)
    print("[Demo 1] Document Scanning Pipeline")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/document_sample.png",
        output=os.path.join(output_dir, "demo_scan")
    )
    cmd_scan(demo_args)

    # Demo 2: Edge detection comparison
    print("\n" + "-" * 50)
    print("[Demo 2] Edge Detection Comparison")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/shapes_sample.png",
        output=os.path.join(output_dir, "demo_edges")
    )
    cmd_edges(demo_args)

    # Demo 3: Image enhancement
    print("\n" + "-" * 50)
    print("[Demo 3] Image Enhancement")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/low_contrast_sample.png",
        output=os.path.join(output_dir, "demo_enhance")
    )
    cmd_enhance(demo_args)

    # Demo 4: Segmentation
    print("\n" + "-" * 50)
    print("[Demo 4] Image Segmentation")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/shapes_sample.png",
        output=os.path.join(output_dir, "demo_segment")
    )
    cmd_segment(demo_args)

    # Demo 5: Feature detection
    print("\n" + "-" * 50)
    print("[Demo 5] Feature Detection")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/shapes_sample.png",
        output=os.path.join(output_dir, "demo_features"),
        max_features=500
    )
    cmd_features(demo_args)

    # Demo 6: Full analysis
    print("\n" + "-" * 50)
    print("[Demo 6] Full Image Analysis")
    print("-" * 50)
    demo_args = argparse.Namespace(
        input="samples/document_sample.png",
        output=os.path.join(output_dir, "demo_analysis")
    )
    cmd_analyze(demo_args)

    print("\n" + "=" * 60)
    print("  Demonstration Complete!")
    print(f"  All results saved in: {output_dir}/")
    print("=" * 60 + "\n")


# ─── CLI ARGUMENT PARSER ─────────────────────────────────────────────


def build_parser():
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="docscan",
        description=(
            "DocScan CV — Document Scanner & Image Analysis CLI Tool\n"
            "A comprehensive computer vision pipeline demonstrating:\n"
            "  • Edge detection (Canny, Sobel, Laplacian)\n"
            "  • Contour detection & geometric analysis\n"
            "  • Perspective transformation\n"
            "  • Image enhancement (CLAHE, thresholding, denoising)\n"
            "  • Color segmentation & watershed\n"
            "  • Feature detection (ORB, Harris corners)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── scan ──
    scan_p = subparsers.add_parser(
        "scan", help="Scan and extract a document from a photo"
    )
    scan_p.add_argument("input", help="Path to input image")
    scan_p.add_argument("-o", "--output", default="output",
                        help="Output directory (default: output)")

    # ── enhance ──
    enh_p = subparsers.add_parser(
        "enhance", help="Apply image enhancement techniques"
    )
    enh_p.add_argument("input", help="Path to input image")
    enh_p.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")

    # ── edges ──
    edge_p = subparsers.add_parser(
        "edges", help="Compare edge detection algorithms"
    )
    edge_p.add_argument("input", help="Path to input image")
    edge_p.add_argument("-o", "--output", default="output",
                        help="Output directory (default: output)")

    # ── segment ──
    seg_p = subparsers.add_parser(
        "segment", help="Apply segmentation techniques"
    )
    seg_p.add_argument("input", help="Path to input image")
    seg_p.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")

    # ── features ──
    feat_p = subparsers.add_parser(
        "features", help="Detect and visualize image features"
    )
    feat_p.add_argument("input", help="Path to input image")
    feat_p.add_argument("-o", "--output", default="output",
                        help="Output directory (default: output)")
    feat_p.add_argument("--max-features", type=int, default=500,
                        help="Maximum ORB features (default: 500)")

    # ── analyze ──
    ana_p = subparsers.add_parser(
        "analyze", help="Run full image analysis (edges, contours, features)"
    )
    ana_p.add_argument("input", help="Path to input image")
    ana_p.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")

    # ── batch ──
    batch_p = subparsers.add_parser(
        "batch", help="Batch process all images in a directory"
    )
    batch_p.add_argument("input_dir", help="Directory containing images")
    batch_p.add_argument("-o", "--output", default="output",
                         help="Output directory (default: output)")

    # ── demo ──
    demo_p = subparsers.add_parser(
        "demo", help="Run full demo with generated sample images"
    )
    demo_p.add_argument("-o", "--output", default="output",
                        help="Output directory (default: output)")

    return parser


# ─── MAIN ─────────────────────────────────────────────────────────────


def main():
    """Entry point for the CLI application."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    start_time = time.time()

    commands = {
        "scan": cmd_scan,
        "enhance": cmd_enhance,
        "edges": cmd_edges,
        "segment": cmd_segment,
        "features": cmd_features,
        "analyze": cmd_analyze,
        "batch": cmd_batch,
        "demo": cmd_demo,
    }

    handler = commands.get(args.command)
    if handler:
        try:
            handler(args)
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERROR] {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    main()
