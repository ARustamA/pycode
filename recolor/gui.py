"""
Streamlit интерфейс для приложения перекраски одежды.
"""

import streamlit as st
from typing import List, Tuple
import io
from PIL import Image
import cv2
import numpy as np

from .utils import (
    hex_to_bgr,
    rgb_to_bgr,
    load_image,
    bgr_to_rgb,
    create_cloth_mask,
    create_auto_mask
)
from .core import recolor_image_lab, recolor_image_lab_auto, process_multiple_images


def setup_page():
    """Настройка страницы Streamlit."""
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


def create_sidebar() -> Tuple[List[Tuple[int, int, int]], str, float, Tuple, Tuple]:
    """
    Создает сайдбар с настройками.
    
    Returns:
        Кортеж (colors, mask_mode, strength, hsv_lower, hsv_upper)
        mask_mode: "Автоматический" или "Ручной (HSV)"
    """
    with st.sidebar:
        st.header("Настройки")
        
        # Выбор цвета
        colors = color_selection_section()
        
        # Настройки маски
        mask_mode, strength, hsv_lower, hsv_upper = mask_settings_section()
        
        return colors, mask_mode, strength, hsv_lower, hsv_upper


def color_selection_section() -> List[Tuple[int, int, int]]:
    """Секция выбора цвета с возможностью отключения."""
    st.subheader("Цвета для перекраски")
    
    color_mode = st.radio(
        "Формат цвета",
        ["HEX", "RGB", "Color Picker"],
        index=0
    )
    
    colors = []
    
    if color_mode == "HEX":
        colors = hex_color_section()
    elif color_mode == "RGB":
        colors = rgb_color_section()
    else:  # Color Picker
        colors = color_picker_section()
    
    # Показываем выбранные цвета и добавляем чекбоксы для отключения
    if colors:
        st.markdown(f"**Выбрано цветов:** {len(colors)}")
        st.markdown("**Выберите цвета для применения:**")
        
        selected_colors = []
        for i, color in enumerate(colors):
            # Конвертируем BGR обратно в HEX для отображения
            b, g, r = color
            hex_color = f"#{r:02x}{g:02x}{b:02x}".upper()
            # Чекбокс
            if st.checkbox(f"Цвет {i+1}: {hex_color}", value=True, key=f"color_checkbox_{i}"):
                selected_colors.append(color)
        
        # Если ни один цвет не выбран, показываем предупреждение
        if not selected_colors:
            st.warning("Не выбран ни один цвет. Будет применен первый цвет.")
            selected_colors = [colors[0]]
        
        return selected_colors
    
    return colors


def hex_color_section() -> List[Tuple[int, int, int]]:
    """Секция выбора цвета в HEX формате."""
    hex_input = st.text_input(
        "HEX цвета (через запятую)", 
        "#FF0000, #00FF00, #0000FF, #FFFF00, #000000, #FFFFFF"
    )
    st.caption("По умолчанию: красный, зеленый, синий, желтый, черный, белый")
    
    colors = []
    if hex_input:
        hex_list = [h.strip() for h in hex_input.split(",")]
        for hex_color in hex_list:
            try:
                bgr = hex_to_bgr(hex_color)
                colors.append(bgr)
                st.color_picker(f"Цвет {hex_color}", hex_color, disabled=True)
            except ValueError as e:
                st.error(f"Ошибка в цвете {hex_color}: {e}")
    
    return colors


def rgb_color_section() -> List[Tuple[int, int, int]]:
    """Секция выбора цвета в RGB формате."""
    st.markdown("**Основной цвет:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        r = st.number_input("R", 0, 255, 255, key="r_main")
    with col2:
        g = st.number_input("G", 0, 255, 0, key="g_main")
    with col3:
        b = st.number_input("B", 0, 255, 0, key="b_main")
    colors = [rgb_to_bgr(r, g, b)]
    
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
    
    st.caption("Основной + желтый + черный + белый")
    return colors


def color_picker_section() -> List[Tuple[int, int, int]]:
    """Секция выбора цвета через Color Picker."""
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
    colors = []
    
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
    
    # Предупреждение для ахроматических цветов
    if achromatic_warning:
        st.info(
            f"Цвета {', '.join(achromatic_colors)} являются ахроматическими (черный/белый). "
            "В LAB пространстве они имеют нейтральные значения A/B=128. "
            "Применена автоматическая коррекция для обеспечения видимого изменения."
        )
    
    return colors


def mask_settings_section() -> Tuple[str, float, Tuple, Tuple]:
    """
    Секция настроек маски.
    
    Returns:
        Кортеж (mask_mode, strength, hsv_lower, hsv_upper)
        mask_mode: "auto" или "manual"
    """
    st.subheader("Настройки маски")
    
    mask_mode = st.radio(
        "Режим маски",
        ["Автоматический", "Ручной (HSV)"],
        index=0,
        help="Автоматический режим определяет основной цвет объекта и строит маску вокруг него. Ручной режим позволяет задать HSV диапазон вручную."
    )
    
    strength = st.slider("Сила перекраски", 0.1, 2.0, 1.0, 0.1)
    
    hsv_lower = None
    hsv_upper = None
    
    if mask_mode == "Ручной (HSV)":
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
    else:
        st.info("Автоматический режим: маска будет построена на основе доминирующего цвета объекта.")
    
    return mask_mode, strength, hsv_lower, hsv_upper


def main_content(colors: List[Tuple[int, int, int]],
                mask_mode: str,
                strength: float,
                hsv_lower: Tuple[int, int, int],
                hsv_upper: Tuple[int, int, int]):
    """Основное содержимое страницы."""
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
            preview_section(uploaded_files, colors, mask_mode, strength, hsv_lower, hsv_upper)
        
        with tab2:
            results_section(uploaded_files, colors, mask_mode, strength, hsv_lower, hsv_upper)
    
    elif not uploaded_files:
        st.info("Загрузите изображения для начала работы")
    elif not colors:
        st.warning("Выберите хотя бы один цвет для перекраски")


def preview_section(uploaded_files, colors, mask_mode, strength, hsv_lower, hsv_upper):
    """Секция предпросмотра."""
    st.subheader("Предпросмотр перекраски")
    
    # Показываем первое изображение с разными цветами
    if uploaded_files:
        img = load_image(uploaded_files[0])
        img_rgb = bgr_to_rgb(img)
        
        st.image(img_rgb, caption="Оригинальное изображение", use_column_width=True)
        
        # Показываем маску
        bgr = img[:, :, :3] if img.shape[2] == 4 else img
        if mask_mode == "Ручной (HSV)":
            mask = create_cloth_mask(bgr, hsv_lower, hsv_upper)
            st.image(mask, caption="Маска ткани (ручная)", use_column_width=True, clamp=True)
        else:
            mask = create_auto_mask(img)
            if mask is not None:
                st.image(mask, caption="Маска ткани (автоматическая)", use_column_width=True, clamp=True)
            else:
                st.warning("Не удалось создать автоматическую маску. Используется полное изображение.")
                mask = np.ones(bgr.shape[:2], dtype=np.float32)
        
        # Показываем перекрашенные версии
        cols = st.columns(min(len(colors), 4))
        for idx, color in enumerate(colors):
            if idx < len(cols):
                with cols[idx]:
                    if mask_mode == "Ручной (HSV)":
                        recolored = recolor_image_lab(img, color, mask, strength)
                    else:
                        # Конвертируем BGR в RGB для recolor_image_lab_auto
                        r, g, b = color[2], color[1], color[0]  # BGR -> RGB
                        recolored = recolor_image_lab_auto(img, (r, g, b), strength)
                    recolored_rgb = bgr_to_rgb(recolored)
                    st.image(recolored_rgb, caption=f"Цвет {idx+1}", use_column_width=True)


def results_section(uploaded_files, colors, mask_mode, strength, hsv_lower, hsv_upper):
    """Секция результатов."""
    st.subheader("Обработка всех изображений")
    
    if st.button("Начать обработку", type="primary"):
        with st.spinner("Обработка..."):
            import os
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            results = []
            
            # Обрабатываем каждое изображение
            for i, uploaded_file in enumerate(uploaded_files):
                img = load_image(uploaded_file)
                
                for j, color in enumerate(colors):
                    if mask_mode == "Ручной (HSV)":
                        # Ручной режим: используем recolor_image_lab
                        bgr = img[:, :, :3] if img.shape[2] == 4 else img
                        mask = create_cloth_mask(bgr, hsv_lower, hsv_upper)
                        recolored = recolor_image_lab(img, color, mask, strength)
                    else:
                        # Автоматический режим: используем recolor_image_lab_auto
                        r, g, b = color[2], color[1], color[0]  # BGR -> RGB
                        recolored = recolor_image_lab_auto(img, (r, g, b), strength)
                    
                    # Сохраняем результат
                    filename = f"image_{i+1}_color_{j+1}.png"
                    filepath = os.path.join(output_dir, filename)
                    cv2.imwrite(filepath, recolored)
                    
                    results.append((filename, recolored))
            
            st.success(f"Обработано {len(results)} изображений")
            
            # Показываем результаты
            st.subheader("Результаты")
            
            # Группируем по исходным изображениям
            for i in range(len(uploaded_files)):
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
            
            st.info(f"Все файлы сохранены в папку '{output_dir}/'")


def info_section():
    """Информационная секция."""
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
        - Автоматическая коррекция ахроматических цветов (черный, белый)
        
        ### Алгоритм
        1. Создание маски ткани по HSV диапазону
        2. Конвертация в LAB цветовое пространство
        3. Расчет коэффициента blending с учетом яркости и насыщенности
        4. Изменение A/B каналов относительно целевого цвета
        5. Сохранение L канала (яркости) неизменным
        """)
    
    with st.expander("📋 Пример кода"):
        st.code("""
# Базовое использование
from recolor.core import recolor_image_lab
from recolor.utils import hex_to_bgr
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


def run():
    """Основная функция запуска интерфейса."""
    setup_page()
    colors, mask_mode, strength, hsv_lower, hsv_upper = create_sidebar()
    main_content(colors, mask_mode, strength, hsv_lower, hsv_upper)
    info_section()
    
    # Добавляем точку входа для Streamlit
    st.markdown("---")
    st.caption("Приложение для перекраски одежды | LAB Color Blending")