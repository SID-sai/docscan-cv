"""
I/O and Visualization Helpers
=============================
Utility functions for loading, saving, and visualizing images.
Provides comparison grids, histogram generation, and image info reporting.
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CLI usage
import matplotlib.pyplot as plt


def load_image(path):
    """
    Load an image from disk.

    Parameters:
        path (str): Path to the image file.

    Returns:
        np.ndarray: Loaded BGR image.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If OpenCV cannot decode the file.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Could not read image: {path}")

    return image


def save_image(image, path):
    """
    Save an image to disk, creating parent directories if needed.

    Parameters:
        image (np.ndarray): Image to save.
        path (str): Output file path (extension determines format).

    Returns:
        str: Absolute path of the saved file.
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".",
                exist_ok=True)
    cv2.imwrite(path, image)
    return os.path.abspath(path)


def create_output_dir(base_dir="output"):
    """
    Create the output directory if it doesn't exist.

    Parameters:
        base_dir (str): Path for the output directory.

    Returns:
        str: Absolute path of the output directory.
    """
    os.makedirs(base_dir, exist_ok=True)
    return os.path.abspath(base_dir)


def save_comparison_grid(images, titles, output_path, cols=3,
                         figsize_per_image=(5, 4)):
    """
    Save a grid of images as a single comparison figure.

    Parameters:
        images (list): List of images (BGR or grayscale).
        titles (list): Title for each image.
        output_path (str): Where to save the grid image.
        cols (int): Number of columns in the grid.
        figsize_per_image (tuple): (width, height) per subplot.

    Returns:
        str: Path to the saved grid image.
    """
    n = len(images)
    rows = (n + cols - 1) // cols
    fig_width = cols * figsize_per_image[0]
    fig_height = rows * figsize_per_image[1]

    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx in range(rows * cols):
        row, col = divmod(idx, cols)
        ax = axes[row][col]

        if idx < n:
            img = images[idx]
            if len(img.shape) == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(titles[idx], fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path)
                else ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    return output_path


def generate_histogram(image, output_path, title="Pixel Intensity Histogram"):
    """
    Generate and save a histogram visualization of pixel intensities.
    For color images, separate histograms are plotted for B, G, R channels.
    For grayscale images, a single histogram is plotted.

    Parameters:
        image (np.ndarray): Input image.
        output_path (str): Path to save the histogram plot.
        title (str): Plot title.

    Returns:
        str: Path to the saved histogram.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    if len(image.shape) == 3:
        colors = ("b", "g", "r")
        labels = ("Blue", "Green", "Red")
        for i, (color, label) in enumerate(zip(colors, labels)):
            hist = cv2.calcHist([image], [i], None, [256], [0, 256])
            ax.plot(hist, color=color, label=label, alpha=0.7)
        ax.legend()
    else:
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        ax.plot(hist, color="gray", label="Intensity")
        ax.fill_between(range(256), hist.flatten(), alpha=0.3, color="gray")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Frequency")
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path)
                else ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def print_image_info(image, name="Image"):
    """
    Print detailed information about an image to the console.

    Parameters:
        image (np.ndarray): Input image.
        name (str): Label for the image in output.
    """
    print(f"\n{'='*50}")
    print(f"  {name} Information")
    print(f"{'='*50}")
    print(f"  Shape      : {image.shape}")
    print(f"  Dtype      : {image.dtype}")
    print(f"  Size       : {image.shape[1]}×{image.shape[0]} pixels")

    if len(image.shape) == 3:
        print(f"  Channels   : {image.shape[2]}")
        print(f"  Color space: BGR")
    else:
        print(f"  Channels   : 1 (Grayscale)")

    print(f"  Min value  : {image.min()}")
    print(f"  Max value  : {image.max()}")
    print(f"  Mean value : {image.mean():.2f}")
    print(f"  Std dev    : {image.std():.2f}")
    print(f"  Memory     : {image.nbytes / 1024:.1f} KB")
    print(f"{'='*50}\n")
