"""
Приложение для перекраски одежды на изображениях с использованием LAB color blending.
Поддерживает несколько изображений и цветов, сохраняет альфа-канал и прозрачность.

Этот файл является точкой входа для Streamlit приложения.
Основная логика вынесена в модуль `recolor`.
"""

import sys
import os

# Добавляем текущую директорию в путь для импорта модуля recolor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Реэкспорт функций из модуля recolor для обратной совместимости
from recolor.core import (
    recolor_image_lab,
    recolor_image_lab_auto,
    process_multiple_images,
)
from recolor.utils import (
    hex_to_bgr,
    rgb_to_bgr,
    create_cloth_mask,
    create_auto_mask,
    load_image,
    bgr_to_rgb,
)
from recolor.gui import run, create_sidebar, main_content, preview_section, results_section


def main():
    """Основная функция Streamlit приложения (для обратной совместимости)."""
    run()


if __name__ == "__main__":
    main()