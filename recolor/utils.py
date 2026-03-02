"""
Вспомогательные функции для работы с изображениями и цветами.
"""

import cv2
import numpy as np
from typing import Tuple, List


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """
    Конвертирует HEX цвет (#RRGGBB) в BGR формат для OpenCV.
    
    Args:
        hex_color: Строка с HEX цветом, например "#FF0000"
    
    Returns:
        Кортеж (b, g, r)
    
    Raises:
        ValueError: Если формат цвета неверный
    
    Пример:
        >>> from recolor.utils import hex_to_bgr
        >>> hex_to_bgr("#FF0000")
        (0, 0, 255)  # Красный в BGR
    """
    hex_color = hex_color.strip().lstrip('#')
    if len(hex_color) != 6:
        raise ValueError(f"Некорректный HEX формат: {hex_color}")
    
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    
    return (b, g, r)


def rgb_to_bgr(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """
    Конвертирует RGB в BGR.
    
    Args:
        r, g, b: Значения от 0 до 255
    
    Returns:
        Кортеж (b, g, r)
    
    Пример:
        >>> from recolor.utils import rgb_to_bgr
        >>> rgb_to_bgr(255, 0, 0)
        (0, 0, 255)  # Красный в BGR
    """
    return (b, g, r)


def create_cloth_mask(bgr_image: np.ndarray, 
                     hsv_lower: Tuple[int, int, int] = (85, 20, 20),
                     hsv_upper: Tuple[int, int, int] = (140, 255, 255)) -> np.ndarray:
    """
    Создает маску ткани по HSV диапазону (голубой цвет по умолчанию).
    
    Args:
        bgr_image: Изображение в формате BGR
        hsv_lower: Нижняя граница HSV
        hsv_upper: Верхняя граница HSV
    
    Returns:
        Маска в формате float32 от 0.0 до 1.0
    
    Пример:
        >>> from recolor.utils import create_cloth_mask
        >>> mask = create_cloth_mask(bgr_image)
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper)).astype(np.float32) / 255.0
    # Размытие для мягких границ
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    return mask


def load_image(file) -> np.ndarray:
    """
    Загружает изображение из файла или байтов.
    
    Args:
        file: Файловый объект или путь
    
    Returns:
        Изображение в формате BGR с альфа-каналом
    
    Raises:
        ValueError: Если не удалось загрузить изображение
    
    Пример:
        >>> from recolor.utils import load_image
        >>> img = load_image("dress.png")
        >>> img = load_image(uploaded_file)  # Streamlit UploadedFile
    """
    if hasattr(file, 'read'):
        # Для Streamlit UploadedFile: сбрасываем позицию и читаем
        file.seek(0)
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
        # Сбрасываем позицию обратно для возможного повторного чтения
        file.seek(0)
    else:
        # Читаем из пути
        img = cv2.imread(file, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        raise ValueError(f"Не удалось загрузить изображение: {file}")
    
    return img


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Конвертирует BGR в RGB для отображения.
    
    Args:
        image: Изображение в формате BGR (с альфа-каналом или без)
    
    Returns:
        Изображение в формате RGB
    
    Пример:
        >>> from recolor.utils import bgr_to_rgb
        >>> rgb_image = bgr_to_rgb(bgr_image)
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.dstack([rgb, alpha])
    else:
        return image


def validate_colors(colors: List[str]) -> List[Tuple[int, int, int]]:
    """
    Валидирует и конвертирует список цветов в формате HEX в BGR.

    Args:
        colors: Список цветов в формате HEX

    Returns:
        Список цветов в формате BGR

    Raises:
        ValueError: Если какой-либо цвет имеет неверный формат
    """
    result = []
    for color in colors:
        result.append(hex_to_bgr(color))
    return result


def create_auto_mask(image: np.ndarray, hue_tolerance: int = 15) -> np.ndarray:
    """
    Автоматически определяет основной цвет объекта
    и строит HSV маску вокруг него.

    Args:
        image: Изображение в формате BGR с альфа-каналом или без
        hue_tolerance: Допуск по оттенку (Hue) в градусах

    Returns:
        Маска в формате float32 от 0.0 до 1.0, или None если объект не найден
    """
    has_alpha = image.shape[2] == 4

    if has_alpha:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3] > 0
    else:
        bgr = image
        alpha = np.ones(bgr.shape[:2], dtype=bool)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Берём только непрозрачные пиксели
    object_pixels = hsv[alpha]

    if len(object_pixels) == 0:
        return None

    # Находим доминирующий Hue
    hues = object_pixels[:, 0]
    hist = np.bincount(hues, minlength=180)
    dominant_hue = np.argmax(hist)

    lower_h = max(0, dominant_hue - hue_tolerance)
    upper_h = min(179, dominant_hue + hue_tolerance)

    lower = np.array([lower_h, 30, 30])
    upper = np.array([upper_h, 255, 255])

    mask = cv2.inRange(hsv, lower, upper).astype(np.float32) / 255.0

    # Учитываем альфу
    if has_alpha:
        mask *= (image[:, :, 3].astype(np.float32) / 255.0)

    mask = cv2.GaussianBlur(mask, (9, 9), 0)

    return mask