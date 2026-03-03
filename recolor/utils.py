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
    blur_kernel: int = 9,
    morph_iterations: int = 1,
) -> np.ndarray:
    """
    Создает маску ткани по HSV диапазону (голубой цвет по умолчанию).

    Args:
        bgr_image: Изображение в формате BGR
        hsv_lower: Нижняя граница HSV
        hsv_upper: Верхняя граница HSV
        blur_kernel: Размер ядра GaussianBlur (нечётное число, 1-21)
        morph_iterations: Количество итераций морфологической обработки (0-3)

    Returns:
        Маска в формате float32 от 0.0 до 1.0
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper)).astype(
        np.float32
    ) / 255.0
    
    # Морфологическая обработка для чётких границ
    if morph_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_uint8 = cv2.dilate(mask_uint8, kernel, iterations=morph_iterations)
        mask_uint8 = cv2.erode(mask_uint8, kernel, iterations=morph_iterations)
        mask = mask_uint8.astype(np.float32) / 255.0
    
    # Размытие для мягких границ
    if blur_kernel > 1:
        blur_kernel = max(3, blur_kernel) if blur_kernel % 2 == 1 else blur_kernel + 1
        blur_kernel = min(blur_kernel, 21)
        mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    
    return mask


def create_auto_mask(
    bgr_image: np.ndarray,
    alpha_channel: Optional[np.ndarray] = None,
    hue_tolerance: int = 15,
    blur_kernel: int = 9,
    morph_iterations: int = 1,
    use_kmeans: bool = False,
    kmeans_clusters: int = 3,
) -> np.ndarray:
    """
    Автоматически определяет маску по доминирующему цвету объекта.

    Args:
        bgr_image: Изображение в формате BGR
        alpha_channel: Альфа-канал (если None, используется весь кадр)
        hue_tolerance: Допуск по оттенку (градусы)
        blur_kernel: Размер ядра GaussianBlur (нечётное число, 1-21)
        morph_iterations: Количество итераций морфологической обработки (0-3)
        use_kmeans: Использовать K-Means для кластеризации цветов
        kmeans_clusters: Количество кластеров для K-Means

    Returns:
        Маска в формате float32 от 0.0 до 1.0
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # Если есть альфа-канал, учитываем только непрозрачные пиксели
    if alpha_channel is not None:
        opaque = alpha_channel > 0
        h_values = h_channel[opaque]
        s_values = s_channel[opaque]
        v_values = v_channel[opaque]
    else:
        # Исключаем слишком тёмные пиксели (фон)
        mask_valid = v_channel > 20
        h_values = h_channel[mask_valid]
        s_values = s_channel[mask_valid]
        v_values = v_channel[mask_valid]

    if len(h_values) == 0:
        return np.zeros_like(h_channel, dtype=np.float32)

    # Определяем доминирующий оттенок
    if use_kmeans and len(h_values) > kmeans_clusters:
        # K-Means кластеризация для нескольких оттенков
        dominant_hue = _get_dominant_hue_kmeans(
            h_values, s_values, v_values, kmeans_clusters
        )
    else:
        # Гистограмма
        hist, bins = np.histogram(h_values, bins=180, range=(0, 180))
        dominant_hue = bins[np.argmax(hist)]

    # Диапазон вокруг доминирующего оттенка
    lower_hue = int((dominant_hue - hue_tolerance) % 180)
    upper_hue = int((dominant_hue + hue_tolerance) % 180)

    # Создание маски (учёт циклического характера Hue)
    if lower_hue < upper_hue:
        mask = cv2.inRange(
            hsv, np.array([lower_hue, 20, 20]), np.array([upper_hue, 255, 255])
        )
    else:
        mask1 = cv2.inRange(hsv, np.array([lower_hue, 20, 20]), np.array([180, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([0, 20, 20]), np.array([upper_hue, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)

    mask = mask.astype(np.float32) / 255.0

    # Умножение на альфа-канал (если есть)
    if alpha_channel is not None:
        mask = mask * (alpha_channel.astype(np.float32) / 255.0)

    # Морфологическая обработка
    if morph_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_uint8 = cv2.dilate(mask_uint8, kernel, iterations=morph_iterations)
        mask_uint8 = cv2.erode(mask_uint8, kernel, iterations=morph_iterations)
        mask = mask_uint8.astype(np.float32) / 255.0

    # Размытие для мягких границ
    if blur_kernel > 1:
        blur_kernel = max(3, blur_kernel) if blur_kernel % 2 == 1 else blur_kernel + 1
        blur_kernel = min(blur_kernel, 21)
        mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)

    return mask


def _get_dominant_hue_kmeans(
    h_values: np.ndarray,
    s_values: np.ndarray,
    v_values: np.ndarray,
    n_clusters: int = 3,
) -> float:
    """
    Определяет доминирующий оттенок через K-Means кластеризацию.

    Args:
        h_values: Массив значений Hue
        s_values: Массив значений Saturation
        v_values: Массив значений Value
        n_clusters: Количество кластеров

    Returns:
        Доминирующий оттенок (Hue)
    """
    # Объединяем HSV значения для кластеризации
    data = np.stack([h_values, s_values, v_values], axis=1).astype(np.float32)
    
    # Нормализуем Hue (0-180), S и V (0-255)
    data[:, 0] /= 180.0
    data[:, 1:] /= 255.0
    
    # K-Means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    flags = cv2.KMEANS_RANDOM_CENTERS
    
    try:
        compactness, labels, centers = cv2.kmeans(
            data, n_clusters, None, criteria, 5, flags
        )
        
        # Находим largest cluster
        unique, counts = np.unique(labels, return_counts=True)
        dominant_cluster = unique[np.argmax(counts)]
        
        # Возвращаем Hue доминирующего кластера
        dominant_hue = centers[dominant_cluster][0] * 180.0
        return dominant_hue
        
    except Exception:
        # Fallback к гистограмме
        hist, bins = np.histogram(h_values, bins=180, range=(0, 180))
        return bins[np.argmax(hist)]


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


def remove_background_hsv(
    bgr_image: np.ndarray,
    hsv_lower: Tuple[int, int, int] = (35, 40, 40),
    hsv_upper: Tuple[int, int, int] = (85, 255, 255),
    invert: bool = False,
) -> np.ndarray:
    """
    Удаляет фон по HSV диапазону (по умолчанию зеленый экран).

    Args:
        bgr_image: Изображение в формате BGR
        hsv_lower: Нижняя граница HSV для фона
        hsv_upper: Верхняя граница HSV для фона
        invert: Если True, удаляет все, кроме диапазона (фон остается)

    Returns:
        Изображение с альфа-каналом (прозрачный фон)
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))

    if invert:
        mask = cv2.bitwise_not(mask)

    # Убираем шум
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Создаем альфа-канал
    alpha = mask.astype(np.uint8) * 255

    # Добавляем альфа-канал к изображению
    if bgr_image.shape[2] == 3:
        bgr_with_alpha = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2BGRA)
    else:
        bgr_with_alpha = bgr_image.copy()

    bgr_with_alpha[:, :, 3] = alpha

    return bgr_with_alpha


def remove_background_by_corners(
    bgr_image: np.ndarray,
    tolerance: int = 25,
) -> np.ndarray:
    """
    Удаляет фон, определяя его по цвету углов изображения.
    Подходит для серых/шахматных фонов.

    Args:
        bgr_image: Изображение в формате BGR
        tolerance: Допуск по расстоянию цвета до фона (0-255)

    Returns:
        Изображение с альфа-каналом (прозрачный фон)
    """
    h, w = bgr_image.shape[:2]

    # Берем цвета 4 углов
    corners = np.array([
        bgr_image[0, 0],
        bgr_image[0, w - 1],
        bgr_image[h - 1, 0],
        bgr_image[h - 1, w - 1],
    ])

    # Средний цвет фона
    bg_color = np.mean(corners, axis=0)

    # Вычисляем расстояние цвета до фона
    diff = np.linalg.norm(
        bgr_image.astype(np.float32) - bg_color,
        axis=2
    )

    # Создаем маску: все близкое к фону удаляем
    mask = diff > tolerance
    mask = mask.astype(np.uint8)

    # Морфология
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Мягкая граница
    mask = cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 0)

    alpha = (mask * 255).astype(np.uint8)

    # Добавляем альфа-канал
    if bgr_image.shape[2] == 3:
        bgra = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2BGRA)
    else:
        bgra = bgr_image.copy()
    bgra[:, :, 3] = alpha

    return bgra


def remove_background_grabcut(
    bgr_image: np.ndarray,
    rect: Optional[Tuple[int, int, int, int]] = None,
    iterations: int = 5,
) -> np.ndarray:
    """
    Удаляет фон с помощью алгоритма GrabCut.

    Args:
        bgr_image: Изображение в формате BGR
        rect: Прямоугольник (x, y, width, height) вокруг объекта.
              Если None, используется весь кадр с отступом 20px.
        iterations: Количество итераций GrabCut

    Returns:
        Изображение с альфа-каналом (прозрачный фон)
    """
    if bgr_image.shape[2] == 4:
        # Уже есть альфа-канал, возвращаем как есть
        return bgr_image

    h, w = bgr_image.shape[:2]
    if rect is None:
        # Автоматический прямоугольник: отступ 20px от краев
        rect = (20, 20, w - 40, h - 40)

    mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        bgr_image,
        mask,
        rect,
        bgd_model,
        fgd_model,
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )

    # mask == 2 или 0 - фон, mask == 1 или 3 - передний план
    foreground_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")

    # Улучшаем маску морфологией
    kernel = np.ones((3, 3), np.uint8)
    foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_CLOSE, kernel)
    foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)

    # Создаем альфа-канал
    alpha = foreground_mask * 255

    # Добавляем альфа-канал
    bgr_with_alpha = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2BGRA)
    bgr_with_alpha[:, :, 3] = alpha

    return bgr_with_alpha


def remove_background_rembg(
    bgr_image: np.ndarray,
    alpha_matting: bool = True,
    alpha_matting_foreground_threshold: int = 240,
    alpha_matting_background_threshold: int = 10,
) -> np.ndarray:
    """
    Удаляет фон с помощью нейросети rembg (U^2-Net).

    Args:
        bgr_image: Изображение в формате BGR
        alpha_matting: Использовать маттинг для мягких границ
        alpha_matting_foreground_threshold: Порог переднего плана (0-255)
        alpha_matting_background_threshold: Порог фона (0-255)

    Returns:
        Изображение с альфа-каналом (прозрачный фон)

    Note:
        Требуется установка пакетов: pip install rembg onnxruntime
    """
    try:
        from rembg import remove
        from PIL import Image
        import io

        # Конвертируем BGR → RGB → PIL
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # Удаляем фон
        output = remove(
            pil_img,
            alpha_matting=alpha_matting,
            alpha_matting_foreground_threshold=alpha_matting_foreground_threshold,
            alpha_matting_background_threshold=alpha_matting_background_threshold,
        )

        # Конвертируем обратно в BGR с альфа-каналом
        output_array = np.array(output)
        if output_array.shape[2] == 4:
            # RGBA → BGRA
            bgra = cv2.cvtColor(output_array, cv2.COLOR_RGBA2BGRA)
            return bgra
        else:
            # RGB → BGR + альфа
            bgr = cv2.cvtColor(output_array, cv2.COLOR_RGB2BGR)
            alpha = np.ones_like(bgr[:, :, 0]) * 255
            return np.dstack([bgr, alpha])

    except ImportError as e:
        missing_module = e.name if hasattr(e, 'name') else 'unknown'
        raise ImportError(
            f"Пакет rembg не установлен или отсутствует зависимость '{missing_module}'. "
            f"Установите: pip install rembg onnxruntime"
        ) from e
    except Exception as e:
        raise RuntimeError(f"Ошибка при удалении фона через rembg: {e}") from e