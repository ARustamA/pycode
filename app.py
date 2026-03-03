"""
Приложение для перекраски одежды на изображениях с использованием LAB color blending.
Поддерживает несколько изображений и цветов, сохраняет альфа-канал и прозрачность.
"""

import cv2
import numpy as np
import os
from typing import List, Tuple, Optional
import streamlit as st
from PIL import Image
import io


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
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper)).astype(np.float32) / 255.0
    # Размытие для мягких границ
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    return mask


def recolor_image_lab(image: np.ndarray, 
                     target_bgr: Tuple[int, int, int],
                     mask: Optional[np.ndarray] = None,
                     strength_multiplier: float = 1.0) -> np.ndarray:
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
    color_strength = np.sqrt((A - 128)**2 + (B - 128)**2)
    color_strength_norm = color_strength / np.max(color_strength + 1e-5)
    
    # Финальный коэффициент blending
    blend_strength = mask * shadow_weight * (0.6 + 0.4 * color_strength_norm) * strength_multiplier
    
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


def process_multiple_images(images: List[np.ndarray], 
                          colors: List[Tuple[int, int, int]],
                          output_dir: str = "output") -> List[Tuple[str, np.ndarray]]:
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


def load_image(file) -> np.ndarray:
    """
    Загружает изображение из файла или байтов.
    
    Args:
        file: Файловый объект или путь
    
    Returns:
        Изображение в формате BGR с альфа-каналом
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


def main():
    """Основная функция Streamlit приложения."""
    st.set_page_config(
        page_title="Перекраска одежды",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 Приложение для перекраски одежды")
    st.markdown("""
    Перекрашивает одежду на изображениях с сохранением теней, бликов и прозрачности.
    Использует LAB color blending для естественного результата.
    """)
    
    # Сайдбар для настроек
    with st.sidebar:
        st.header("Настройки")
        
        # Выбор цвета
        st.subheader("Цвета для перекраски")
        
        color_mode = st.radio(
            "Формат цвета",
            ["HEX", "RGB", "Color Picker"],
            index=0
        )
        
        colors = []
        
        if color_mode == "HEX":
            hex_input = st.text_input("HEX цвета (через запятую)", "#FF0000, #00FF00, #0000FF, #FFFF00, #000000, #FFFFFF")
            st.caption("По умолчанию: красный, зеленый, синий, желтый, черный, белый")
            if hex_input:
                hex_list = [h.strip() for h in hex_input.split(",")]
                for hex_color in hex_list:
                    try:
                        bgr = hex_to_bgr(hex_color)
                        colors.append(bgr)
                        st.color_picker(f"Цвет {hex_color}", hex_color, disabled=True)
                    except ValueError as e:
                        st.error(f"Ошибка в цвете {hex_color}: {e}")
            
            # Показываем выбранные цвета
            if colors:
                st.markdown(f"**Выбрано цветов:** {len(colors)}")
        
        elif color_mode == "RGB":
            st.markdown("**Основной цвет:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                r = st.number_input("R", 0, 255, 255, key="r_main")
            with col2:
                g = st.number_input("G", 0, 255, 0, key="g_main")
            with col3:
                b = st.number_input("B", 0, 255, 0, key="b_main")
            colors.append(rgb_to_bgr(r, g, b))
            
            st.markdown("**Дополнительные цвета:**")
            
            # Желтый
            col4, col5, col6 = st.columns(3)
            with col4:
                r_yellow = st.number_input("R желтый", 0, 255, 255, key="r_yellow")
            with col5:
                g_yellow = st.number_input("G желтый", 0, 255, 255, key="g_yellow")
            with col6:
                b_yellow = st.number_input("B желтый", 0, 255, 0, key="b_yellow")
            colors.append(rgb_to_bgr(r_yellow, g_yellow, b_yellow))
            
            # Черный
            col7, col8, col9 = st.columns(3)
            with col7:
                r_black = st.number_input("R черный", 0, 255, 0, key="r_black")
            with col8:
                g_black = st.number_input("G черный", 0, 255, 0, key="g_black")
            with col9:
                b_black = st.number_input("B черный", 0, 255, 0, key="b_black")
            colors.append(rgb_to_bgr(r_black, g_black, b_black))
            
            # Белый
            col10, col11, col12 = st.columns(3)
            with col10:
                r_white = st.number_input("R белый", 0, 255, 255, key="r_white")
            with col11:
                g_white = st.number_input("G белый", 0, 255, 255, key="g_white")
            with col12:
                b_white = st.number_input("B белый", 0, 255, 255, key="b_white")
            colors.append(rgb_to_bgr(r_white, g_white, b_white))
            
            # Показываем выбранные цвета
            if colors:
                st.markdown(f"**Выбрано цветов:** {len(colors)}")
                st.caption("Основной + желтый + черный + белый")
        
        else:  # Color Picker
            st.markdown("**Основные цвета:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                color1 = st.color_picker("Красный", "#FF0000", key="color1")
            with col2:
                color2 = st.color_picker("Зеленый", "#00FF00", key="color2")
            with col3:
                color3 = st.color_picker("Синий", "#0000FF", key="color3")
            
            st.markdown("**Дополнительные цвета:**")
            col4, col5, col6 = st.columns(3)
            with col4:
                color4 = st.color_picker("Желтый", "#FFFF00", key="color4")
            with col5:
                color5 = st.color_picker("Черный", "#000000", key="color5")
            with col6:
                color6 = st.color_picker("Белый", "#FFFFFF", key="color6")
            
            # Проверяем черный и белый цвета
            achromatic_warning = False
            achromatic_colors = []
            
            for color in [color1, color2, color3, color4, color5, color6]:
                if color:
                    try:
                        bgr = hex_to_bgr(color)
                        colors.append(bgr)
                        
                        # Проверяем, является ли цвет ахроматическим (черный, белый, серый)
                        if color.upper() in ["#000000", "#FFFFFF"]:
                            achromatic_warning = True
                            achromatic_colors.append(color)
                    except ValueError:
                        pass
            
            # Показываем выбранные цвета
            if colors:
                st.markdown(f"**Выбрано цветов:** {len(colors)}")
                
                # Предупреждение для ахроматических цветов
                if achromatic_warning:
                    st.warning(
                        f"Цвета {', '.join(achromatic_colors)} являются ахроматическими (черный/белый). "
                        "В LAB пространстве они имеют нейтральные значения A/B=128, поэтому перекраска "
                        "может быть менее заметной. Рекомендуется использовать цветные оттенки."
                    )
        
        # Настройки маски
        st.subheader("Настройки маски")
        strength = st.slider("Сила перекраски", 0.1, 2.0, 1.0, 0.1)
        
        # HSV диапазон для маски
        st.markdown("**HSV диапазон для ткани**")
        col1, col2 = st.columns(2)
        with col1:
            h_low = st.slider("H низ", 0, 180, 85)
            s_low = st.slider("S низ", 0, 255, 20)
            v_low = st.slider("V низ", 0, 255, 20)
        with col2:
            h_high = st.slider("H верх", 0, 180, 140)
            s_high = st.slider("S верх", 0, 255, 255)
            v_high = st.slider("V верх", 0, 255, 255)
        
        hsv_lower = (h_low, s_low, v_low)
        hsv_upper = (h_high, s_high, v_high)
    
    # Основная область
    st.header("Загрузка изображений")
    
    uploaded_files = st.file_uploader(
        "Выберите изображения",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        accept_multiple_files=True
    )
    
    if uploaded_files and colors:
        st.success(f"Загружено {len(uploaded_files)} изображений, выбрано {len(colors)} цветов")
        
        # Создаем вкладки
        tab1, tab2 = st.tabs(["Предпросмотр", "Результаты"])
        
        with tab1:
            st.subheader("Предпросмотр перекраски")
            
            # Показываем первое изображение с разными цветами
            if uploaded_files:
                img = load_image(uploaded_files[0])
                img_rgb = bgr_to_rgb(img)
                
                st.image(img_rgb, caption="Оригинальное изображение", use_column_width=True)
                
                # Показываем маску
                bgr = img[:, :, :3] if img.shape[2] == 4 else img
                mask = create_cloth_mask(bgr, hsv_lower, hsv_upper)
                st.image(mask, caption="Маска ткани", use_column_width=True, clamp=True)
                
                # Показываем перекрашенные версии
                cols = st.columns(min(len(colors), 4))
                for idx, color in enumerate(colors):
                    if idx < len(cols):
                        with cols[idx]:
                            recolored = recolor_image_lab(img, color, mask, strength)
                            recolored_rgb = bgr_to_rgb(recolored)
                            st.image(recolored_rgb, caption=f"Цвет {idx+1}", use_column_width=True)
        
        with tab2:
            st.subheader("Обработка всех изображений")
            
            if st.button("Начать обработку", type="primary"):
                with st.spinner("Обработка..."):
                    # Загружаем все изображения
                    images = []
                    for uploaded_file in uploaded_files:
                        img = load_image(uploaded_file)
                        images.append(img)
                    
                    # Обрабатываем
                    results = process_multiple_images(images, colors)
                    
                    st.success(f"Обработано {len(results)} изображений")
                    
                    # Показываем результаты
                    st.subheader("Результаты")
                    
                    # Группируем по исходным изображениям
                    for i in range(len(images)):
                        st.markdown(f"**Изображение {i+1}**")
                        cols = st.columns(min(len(colors), 4))
                        
                        for j, color in enumerate(colors):
                            result_idx = i * len(colors) + j
                            if result_idx < len(results):
                                filename, recolored = results[result_idx]
                                recolored_rgb = bgr_to_rgb(recolored)
                                
                                if j < len(cols):
                                    with cols[j]:
                                        st.image(recolored_rgb, caption=f"Цвет {j+1}", use_column_width=True)
                                        
                                        # Кнопка скачивания
                                        buf = io.BytesIO()
                                        pil_img = Image.fromarray(recolored_rgb)
                                        pil_img.save(buf, format="PNG")
                                        st.download_button(
                                            label="Скачать",
                                            data=buf.getvalue(),
                                            file_name=filename,
                                            mime="image/png"
                                        )
                    
                    st.info(f"Все файлы сохранены в папку 'output/'")
    
    elif not uploaded_files:
        st.info("Загрузите изображения для начала работы")
    elif not colors:
        st.warning("Выберите хотя бы один цвет для перекраски")
    
    # Информация о приложении
    with st.expander("ℹ️ О приложении"):
        st.markdown("""
        ### Технологии
        - **OpenCV** и **NumPy** для обработки изображений
        - **LAB color blending** для естественной перекраски
        - **Streamlit** для веб-интерфейса
        
        ### Особенности
        - Сохраняет альфа-канал и прозрачность
        - Сохраняет тени и блики через нормализацию яркости
        - Автоматическое определение ткани по HSV диапазону
        - Мягкие границы через Gaussian Blur
        - Поддержка нескольких изображений и цветов
        
        ### Алгоритм
        1. Создание маски ткани по HSV диапазону
        2. Конвертация в LAB цветовое пространство
        3. Расчет коэффициента blending с учетом яркости и насыщенности
        4. Изменение A/B каналов относительно целевого цвета
        5. Сохранение L канала (яркости) неизменным
        """)
    
    # Пример использования
    with st.expander("📋 Пример кода"):
        st.code("""
# Базовое использование
from app import recolor_image_lab, hex_to_bgr
import cv2

# Загружаем изображение
img = cv2.imread("dress.png", cv2.IMREAD_UNCHANGED)

# Целевой цвет (красный)
target_color = hex_to_bgr("#FF0000")

# Перекрашиваем
result = recolor_image_lab(img, target_color)

# Сохраняем
cv2.imwrite("result.png", result)
""")

    # Добавляем точку входа для Streamlit
    st.markdown("---")
    st.caption("Приложение для перекраски одежды | LAB Color Blending")


if __name__ == "__main__":
    main()