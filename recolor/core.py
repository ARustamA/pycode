"""
Основные функции перекраски с использованием LAB color blending.
"""

import cv2
import numpy as np
import os
from typing import List, Tuple, Optional
from .utils import create_cloth_mask, create_auto_mask


def recolor_image_lab(
    image: np.ndarray,
    target_bgr: Tuple[int, int, int],
    mask: Optional[np.ndarray] = None,
    strength_multiplier: float = 1.0,
) -> np.ndarray:
    """
    Перекрашивает изображение с использованием LAB color blending.

    Args:
        image: Изображение в формате BGR с альфа-каналом или без
        target_bgr: Целевой цвет в формате BGR
        mask: Маска области для перекраски (если None, создается автоматически)
        strength_multiplier: Множитель силы перекраски

    Returns:
        Перекрашенное изображение с сохранением альфа-канала
    """
    # Проверяем наличие альфа-канала
    has_alpha = image.shape[2] == 4 if len(image.shape) > 2 else False

    if has_alpha:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3]
    else:
        bgr = image
        alpha = None

    # Создаем маску если не предоставлена
    if mask is None:
        mask = create_cloth_mask(bgr)

    # Конвертируем в LAB
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # Целевой цвет в LAB
    target_bgr_array = np.uint8([[[target_bgr[0], target_bgr[1], target_bgr[2]]]])
    target_lab = cv2.cvtColor(target_bgr_array, cv2.COLOR_BGR2LAB).astype(np.float32)
    _, A_t, B_t = cv2.split(target_lab)

    # Нейтральная точка LAB
    A_neutral = 128
    B_neutral = 128

    # Нормализация яркости для сохранения теней
    L_norm = L / 255.0
    shadow_weight = 1.2 - L_norm
    shadow_weight = np.clip(shadow_weight, 0.4, 1.2)

    # Исходная насыщенность ткани
    color_strength = np.sqrt((A - 128) ** 2 + (B - 128) ** 2)
    color_strength_norm = color_strength / np.max(color_strength + 1e-5)

    # Финальный коэффициент blending
    blend_strength = (
        mask * shadow_weight * (0.6 + 0.4 * color_strength_norm) * strength_multiplier
    )

    # LAB color blending
    A_new = A + (A_t - A_neutral) * blend_strength
    B_new = B + (B_t - B_neutral) * blend_strength

    A_new = np.clip(A_new, 0, 255)
    B_new = np.clip(B_new, 0, 255)

    # Собираем обратно
    lab_out = cv2.merge([L, A_new, B_new]).astype(np.uint8)
    bgr_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)

    # Восстанавливаем альфа-канал если был
    if has_alpha:
        result = np.dstack([bgr_out, alpha])
    else:
        result = bgr_out

    return result


def recolor_image_lab_auto(
    image: np.ndarray,
    target_bgr: Tuple[int, int, int],
    strength_multiplier: float = 1.0,
    hue_tolerance: int = 15,
) -> np.ndarray:
    """
    Перекрашивает изображение с автоматическим определением маски по доминирующему цвету.

    Args:
        image: Изображение в формате BGR с альфа-каналом или без
        target_bgr: Целевой цвет в формате BGR
        strength_multiplier: Множитель силы перекраски
        hue_tolerance: Допуск по оттенку для автоматической маски (градусы)

    Returns:
        Перекрашенное изображение с сохранением альфа-канала
    """
    # Проверяем наличие альфа-канала
    has_alpha = image.shape[2] == 4 if len(image.shape) > 2 else False

    if has_alpha:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3]
    else:
        bgr = image
        alpha = None

    # Автоматическая маска
    mask = create_auto_mask(bgr, alpha, hue_tolerance)

    # Дальнейшая обработка идентична recolor_image_lab
    return recolor_image_lab(image, target_bgr, mask, strength_multiplier)


def process_multiple_images(
    images: List[np.ndarray],
    colors: List[Tuple[int, int, int]],
    output_dir: str = "output",
) -> List[Tuple[str, np.ndarray]]:
    """
    Обрабатывает несколько изображений с несколькими цветами.

    Args:
        images: Список изображений в формате BGR
        colors: Список цветов в формате BGR
        output_dir: Директория для сохранения результатов

    Returns:
        Список кортежей (имя_файла, изображение)
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for i, img in enumerate(images):
        for j, color in enumerate(colors):
            # Перекрашиваем
            recolored = recolor_image_lab(img, color)

            # Генерируем имя файла
            filename = f"image_{i+1}_color_{j+1}.png"
            filepath = os.path.join(output_dir, filename)

            # Сохраняем
            cv2.imwrite(filepath, recolored)

            results.append((filename, recolored))

    return results