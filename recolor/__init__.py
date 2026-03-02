"""
Пакет для перекраски одежды с использованием LAB color blending.
"""

__version__ = "1.0.0"
__author__ = "Recolor Team"

from .core import recolor_image_lab, process_multiple_images
from .gui import run
from .utils import (
    hex_to_bgr,
    rgb_to_bgr,
    create_cloth_mask,
    load_image,
    bgr_to_rgb,
    validate_colors
)

__all__ = [
    "recolor_image_lab",
    "process_multiple_images",
    "run",
    "hex_to_bgr",
    "rgb_to_bgr",
    "create_cloth_mask",
    "load_image",
    "bgr_to_rgb",
    "validate_colors"
]