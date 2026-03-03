"""
Вспомогательные функции для работы с цветами, масками и загрузкой изображений.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """
    Конвертирует HEX цвет (#RRGGBB) в BGR формат для OpenCV.

    Args:
        hex_color: Строка с HEX цветом, например "#FF0000"

    Returns:
        Кортеж (b, g, r)

    Raises:
        ValueError: Если формат цвета неверный
    """
    hex_color = hex_color.strip().lstrip("#")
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
    """
    return (b, g, r)


def create_cloth_mask(
    bgr_image: np.ndarray,
    hsv_lower: Tuple[int, int, int] = (85, 20, 20),
    hsv_upper: Tuple[int, int, int] = (140, 255, 255),
) -> np.ndarray:
    """
    Создает маску ткани по HSV диапазону (голубой цвет по умолчанию).

    Args:
        bgr_image: Изображение в формате BGR
        hsv_lower: Нижняя граница HSV
        hsv_upper: Верхняя граница HSV

    Returns:
        Маска в формате float32 от 0.0 до 1.0
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper)).astype(
        np.float32
    ) / 255.0
    # Размытие для мягких границ
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    return mask


def create_auto_mask(
    bgr_image: np.ndarray,
    alpha_channel: Optional[np.ndarray] = None,
    hue_tolerance: int = 15,
) -> np.ndarray:
    """
    Автоматически определяет маску по доминирующему цвету объекта.

    Args:
        bgr_image: Изображение в формате BGR
        alpha_channel: Альфа-канал (если None, используется весь кадр)
        hue_tolerance: Допуск по оттенку (градусы)

    Returns:
        Маска в формате float32 от 0.0 до 1.0
    """
    # Конвертация в HSV
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]

    # Если есть альфа-канал, учитываем только непрозрачные пиксели
    if alpha_channel is not None:
        opaque = alpha_channel > 0
        h_values = h_channel[opaque]
    else:
        h_values = h_channel.flatten()

    if len(h_values) == 0:
        # Нет непрозрачных пикселей — возвращаем нулевую маску
        return np.zeros_like(h_channel, dtype=np.float32)

    # Определяем доминирующий оттенок (гистограмма)
    hist, bins = np.histogram(h_values, bins=180, range=(0, 180))
    dominant_hue = bins[np.argmax(hist)]

    # Диапазон вокруг доминирующего оттенка
    lower_hue = (dominant_hue - hue_tolerance) % 180
    upper_hue = (dominant_hue + hue_tolerance) % 180

    # Создание маски (учет циклического характера Hue)
    if lower_hue < upper_hue:
        mask = cv2.inRange(
            hsv, np.array([lower_hue, 20, 20]), np.array([upper_hue, 255, 255])
        )
    else:
        # Циклический диапазон (например, 170-10)
        mask1 = cv2.inRange(hsv, np.array([lower_hue, 20, 20]), np.array([180, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([0, 20, 20]), np.array([upper_hue, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)

    mask = mask.astype(np.float32) / 255.0

    # Умножение на альфа-канал (если есть)
    if alpha_channel is not None:
        mask = mask * (alpha_channel.astype(np.float32) / 255.0)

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
    """
    if hasattr(file, "read"):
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


def achromatic_correction(
    target_bgr: Tuple[int, int, int], L: np.ndarray
) -> Tuple[float, float]:
    """
    Корректирует целевые значения A/B для ахроматических цветов (черный, белый, серый).

    Args:
        target_bgr: Целевой цвет в BGR
        L: Массив яркости (0-255)

    Returns:
        Кортеж (A_target, B_target) с коррекцией
    """
    # Конвертируем целевой цвет в LAB
    target_bgr_array = np.uint8([[[target_bgr[0], target_bgr[1], target_bgr[2]]]])
    target_lab = cv2.cvtColor(target_bgr_array, cv2.COLOR_BGR2LAB).astype(np.float32)
    _, A_t, B_t = cv2.split(target_lab)

    # Если цвет близок к нейтральному (A/B ≈ 128), добавляем смещение
    if abs(A_t - 128) < 10 and abs(B_t - 128) < 10:
        # Средняя яркость
        mean_L = np.mean(L)
        if mean_L < 50:  # Темный (черный)
            A_t -= 30
            B_t -= 40
        elif mean_L > 200:  # Светлый (белый)
            A_t += 30
            B_t += 20
        else:  # Серый
            A_t += 25
            B_t -= 25

    return A_t, B_t