"""
Пакет для перекраски объектов на изображениях с использованием LAB color blending.
"""

from .core import (
    recolor_image_lab,
    recolor_image_lab_auto,
    process_multiple_images,
)
from .utils import (
    hex_to_bgr,
    rgb_to_bgr,
    create_cloth_mask,
    create_auto_mask,
    load_image,
    bgr_to_rgb,
    remove_background_hsv,
    remove_background_grabcut,
    remove_background_by_corners,
)
from .gui import run, create_sidebar, main_content, preview_section, results_section

__version__ = "1.0.0"
__all__ = [
    "recolor_image_lab",
    "recolor_image_lab_auto",
    "process_multiple_images",
    "hex_to_bgr",
    "rgb_to_bgr",
    "create_cloth_mask",
    "create_auto_mask",
    "load_image",
    "bgr_to_rgb",
    "remove_background_hsv",
    "remove_background_grabcut",
    "remove_background_by_corners",
    "run",
    "create_sidebar",
    "main_content",
    "preview_section",
    "results_section",
]