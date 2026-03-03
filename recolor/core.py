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
    blur_kernel: int = 9,
    morph_iterations: int = 1,
    use_adaptive_strength: bool = False,
    edge_softness: float = 0.5,
    center_focus: bool = True,
) -> np.ndarray:
    """
    Перекрашивает изображение с использованием LAB color blending.

    Args:
        image: Изображение в формате BGR с альфа-каналом или без
        target_bgr: Целевой цвет в формате BGR
        mask: Маска области для перекраски (если None, создается автоматически)
        strength_multiplier: Множитель силы перекраски
        blur_kernel: Размер ядра GaussianBlur для маски (1-21)
        morph_iterations: Количество итераций морфологической обработки (0-3)
        use_adaptive_strength: Использовать адаптивную силу для плавных переходов
        edge_softness: Мягкость краёв для адаптивной силы (0.0-1.0)
        center_focus: Усиливать центр объекта для адаптивной силы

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
        mask = create_cloth_mask(bgr, blur_kernel=blur_kernel, morph_iterations=morph_iterations)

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
    if use_adaptive_strength:
        # Адаптивная сила с плавными переходами
        adaptive_map = apply_adaptive_strength(
            mask, strength_multiplier, edge_softness, center_focus
        )
        blend_strength = adaptive_map * shadow_weight * (0.6 + 0.4 * color_strength_norm)
    else:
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
    blur_kernel: int = 9,
    morph_iterations: int = 1,
    use_kmeans: bool = False,
    kmeans_clusters: int = 3,
    use_adaptive_strength: bool = False,
    edge_softness: float = 0.5,
    center_focus: bool = True,
) -> np.ndarray:
    """
    Перекрашивает изображение с автоматическим определением маски по доминирующему цвету.

    Args:
        image: Изображение в формате BGR с альфа-каналом или без
        target_bgr: Целевой цвет в формате BGR
        strength_multiplier: Множитель силы перекраски
        hue_tolerance: Допуск по оттенку для автоматической маски (градусы)
        blur_kernel: Размер ядра GaussianBlur для маски (1-21)
        morph_iterations: Количество итераций морфологической обработки (0-3)
        use_kmeans: Использовать K-Means для кластеризации цветов
        kmeans_clusters: Количество кластеров для K-Means
        use_adaptive_strength: Использовать адаптивную силу для плавных переходов
        edge_softness: Мягкость краёв для адаптивной силы (0.0-1.0)
        center_focus: Усиливать центр объекта для адаптивной силы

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
    mask = create_auto_mask(
        bgr,
        alpha,
        hue_tolerance,
        blur_kernel,
        morph_iterations,
        use_kmeans,
        kmeans_clusters,
    )

    # Перекрашиваем с адаптивной силой
    return recolor_image_lab(
        image,
        target_bgr,
        mask,
        strength_multiplier,
        use_adaptive_strength=use_adaptive_strength,
        edge_softness=edge_softness,
        center_focus=center_focus,
    )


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


def apply_adaptive_strength(
    mask: np.ndarray,
    base_strength: float = 1.0,
    edge_softness: float = 0.5,
    center_focus: bool = True,
) -> np.ndarray:
    """
    Создаёт адаптивную карту силы перекраски с плавными переходами.

    Args:
        mask: Базовая маска (float32, 0.0-1.0)
        base_strength: Базовая сила перекраски
        edge_softness: Мягкость краёв (0.0-1.0, больше = мягче)
        center_focus: Если True, усиливает центр объекта

    Returns:
        Адаптивная карта силы (float32)
    """
    strength_map = np.ones_like(mask) * base_strength

    if edge_softness > 0:
        # Размытие маски для плавных краёв
        blurred_mask = cv2.GaussianBlur(mask, (15, 15), 0)
        # Градиент от центра к краям
        edge_factor = 1.0 - (edge_softness * (1.0 - blurred_mask))
        strength_map = strength_map * edge_factor

    if center_focus:
        # Усиливаем центр (виньетка наоборот)
        h, w = mask.shape
        cy, cx = h // 2, w // 2
        
        # Расстояние от центра (0.0 в центре, 1.0 по краям)
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt(((x - cx) / (w / 2)) ** 2 + ((y - cy) / (h / 2)) ** 2)
        dist = np.clip(dist, 0, 1)
        
        # Центральный коэффициент (1.0 в центре, 0.7 по краям)
        center_factor = 1.0 - 0.3 * dist
        strength_map = strength_map * center_factor

    return strength_map * mask