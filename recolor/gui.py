"""
Streamlit интерфейс для приложения перекраски.
"""

import streamlit as st
from PIL import Image
import io
import numpy as np
from typing import List, Tuple

from .core import recolor_image_lab, recolor_image_lab_auto, process_multiple_images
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
    remove_background_rembg,
)


def create_sidebar() -> Tuple[
    List[Tuple[int, int, int]],
    float,
    str,
    Tuple[int, int, int],
    Tuple[int, int, int],
    int,
    int,
    bool,
    int,
    bool,
    float,
    bool,
]:
    """
    Создает боковую панель с настройками.

    Returns:
        colors: Список цветов в формате BGR
        strength: Сила перекраски
        mask_mode: Режим маски ('auto' или 'manual')
        hsv_lower: Нижняя граница HSV (для ручного режима)
        hsv_upper: Верхняя граница HSV (для ручного режима)
        blur_kernel: Размер ядра GaussianBlur
        morph_iterations: Количество итераций морфологии
        use_kmeans: Использовать K-Means для авто-маски
        kmeans_clusters: Количество кластеров K-Means
        use_adaptive_strength: Адаптивная сила перекраски
        edge_softness: Мягкость краёв
        center_focus: Усиливать центр объекта
    """
    with st.sidebar:
        st.header("Настройки")

        # Выбор режима маски
        st.subheader("Режим маски")
        mask_mode = st.radio(
            "Способ определения области перекраски",
            ["Автоматический", "Ручной (HSV)"],
            index=0,
        )

        # Настройки маски
        st.subheader("Настройки маски")
        
        blur_kernel = st.slider(
            "Размытие маски (Blur Kernel)",
            min_value=1,
            max_value=21,
            value=9,
            step=2,
            help="Размер ядра GaussianBlur для мягких границ маски"
        )
        
        morph_iterations = st.slider(
            "Морфология (итерации)",
            min_value=0,
            max_value=3,
            value=1,
            step=1,
            help="Количество итераций морфологической обработки (dilate/erode)"
        )

        # Настройки для автоматического режима
        if mask_mode == "Автоматический":
            st.subheader("Авто-маска")
            
            use_kmeans = st.checkbox(
                "K-Means кластеризация",
                value=False,
                help="Использовать K-Means для определения доминирующего цвета"
            )
            
            if use_kmeans:
                kmeans_clusters = st.slider(
                    "Количество кластеров",
                    min_value=2,
                    max_value=8,
                    value=3,
                    step=1
                )
            else:
                kmeans_clusters = 3
            
            hue_tolerance = st.slider(
                "Допуск оттенка (градусы)",
                min_value=5,
                max_value=45,
                value=15,
                step=5
            )
            # Сохраняем hue_tolerance для передачи в функции
            st.session_state["hue_tolerance"] = hue_tolerance
        else:
            kmeans_clusters = 3
            use_kmeans = False
            st.session_state["hue_tolerance"] = 15

        # Адаптивная сила
        st.subheader("Адаптивная сила")
        use_adaptive_strength = st.checkbox(
            "Использовать адаптивную силу",
            value=False,
            help="Плавные переходы силы перекраски от центра к краям"
        )
        
        if use_adaptive_strength:
            edge_softness = st.slider(
                "Мягкость краёв",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1
            )
            center_focus = st.checkbox(
                "Усиливать центр",
                value=True,
                help="Усиливать перекраску в центре объекта"
            )
        else:
            edge_softness = 0.5
            center_focus = True

        # Базовая сила перекраски
        strength = st.slider(
            "Сила перекраски",
            min_value=0.1,
            max_value=2.0,
            value=1.0,
            step=0.1
        )

        # Выбор цвета
        st.subheader("Цвета для перекраски")

        color_mode = st.radio(
            "Формат цвета",
            ["HEX", "RGB", "Color Picker"],
            index=0,
        )

        colors = []
        color_inputs = []

        if color_mode == "HEX":
            hex_input = st.text_input(
                "HEX цвета (через запятую)",
                "#FF0000, #00FF00, #0000FF, #FFFF00, #000000, #FFFFFF",
            )
            st.caption("По умолчанию: красный, зеленый, синий, желтый, черный, белый")
            if hex_input:
                hex_list = [h.strip() for h in hex_input.split(",")]
                for hex_color in hex_list:
                    try:
                        bgr = hex_to_bgr(hex_color)
                        colors.append(bgr)
                        color_inputs.append(hex_color)
                    except ValueError as e:
                        st.error(f"Ошибка в цвете {hex_color}: {e}")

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
            color_inputs.append(f"RGB({r},{g},{b})")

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
            color_inputs.append(f"RGB({r_yellow},{g_yellow},{b_yellow})")

            # Черный
            col7, col8, col9 = st.columns(3)
            with col7:
                r_black = st.number_input("R черный", 0, 255, 0, key="r_black")
            with col8:
                g_black = st.number_input("G черный", 0, 255, 0, key="g_black")
            with col9:
                b_black = st.number_input("B черный", 0, 255, 0, key="b_black")
            colors.append(rgb_to_bgr(r_black, g_black, b_black))
            color_inputs.append(f"RGB({r_black},{g_black},{b_black})")

            # Белый
            col10, col11, col12 = st.columns(3)
            with col10:
                r_white = st.number_input("R белый", 0, 255, 255, key="r_white")
            with col11:
                g_white = st.number_input("G белый", 0, 255, 255, key="g_white")
            with col12:
                b_white = st.number_input("B белый", 0, 255, 255, key="b_white")
            colors.append(rgb_to_bgr(r_white, g_white, b_white))
            color_inputs.append(f"RGB({r_white},{g_white},{b_white})")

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

            achromatic_warning = False
            achromatic_colors = []

            for color in [color1, color2, color3, color4, color5, color6]:
                if color:
                    try:
                        bgr = hex_to_bgr(color)
                        colors.append(bgr)
                        color_inputs.append(color)

                        # Проверяем, является ли цвет ахроматическим
                        if color.upper() in ["#000000", "#FFFFFF"]:
                            achromatic_warning = True
                            achromatic_colors.append(color)
                    except ValueError:
                        pass

            # Предупреждение для ахроматических цветов
            if achromatic_warning:
                st.warning(
                    f"Цвета {', '.join(achromatic_colors)} являются ахроматическими (черный/белый). "
                    "В LAB пространстве они имеют нейтральные значения A/B=128, поэтому перекраска "
                    "может быть менее заметной. Рекомендуется использовать цветные оттенки."
                )

        # Чекбоксы для выбора цветов (если есть цвета)
        selected_colors = []
        if colors:
            st.subheader("Выбор цветов для обработки")
            st.caption("Отметьте цвета, которые хотите применить")
            for idx, (color, color_input) in enumerate(zip(colors, color_inputs)):
                if st.checkbox(f"Цвет {idx+1}: {color_input}", value=True, key=f"color_{idx}"):
                    selected_colors.append(color)
            colors = selected_colors

        # Показываем выбранные цвета
        if colors:
            st.markdown(f"**Выбрано цветов:** {len(colors)}")
        else:
            st.warning("Не выбрано ни одного цвета")

        # HSV диапазон для ручного режима
        hsv_lower = (85, 20, 20)
        hsv_upper = (140, 255, 255)

        if mask_mode == "Ручной (HSV)":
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

        return (
            colors,
            strength,
            mask_mode,
            hsv_lower,
            hsv_upper,
            blur_kernel,
            morph_iterations,
            use_kmeans,
            kmeans_clusters,
            use_adaptive_strength,
            edge_softness,
            center_focus,
        )


def preview_section(
    uploaded_files,
    colors,
    strength,
    mask_mode,
    hsv_lower,
    hsv_upper,
    blur_kernel,
    morph_iterations,
    use_kmeans,
    kmeans_clusters,
    use_adaptive_strength,
    edge_softness,
    center_focus,
):
    """Секция предпросмотра с маской и перекрашенными версиями."""
    st.subheader("Предпросмотр перекраски")

    if uploaded_files:
        img = load_image(uploaded_files[0])
        img_rgb = bgr_to_rgb(img)

        st.image(img_rgb, caption="Оригинальное изображение", use_column_width=True)

        # Показываем маску
        bgr = img[:, :, :3] if img.shape[2] == 4 else img
        hue_tolerance = st.session_state.get("hue_tolerance", 15)
        
        if mask_mode == "Автоматический":
            alpha = img[:, :, 3] if img.shape[2] == 4 else None
            mask = create_auto_mask(
                bgr,
                alpha,
                hue_tolerance,
                blur_kernel,
                morph_iterations,
                use_kmeans,
                kmeans_clusters,
            )
            mask_caption = "Автоматическая маска"
        else:
            mask = create_cloth_mask(bgr, hsv_lower, hsv_upper, blur_kernel, morph_iterations)
            mask_caption = "Маска ткани (ручная)"

        st.image(mask, caption=mask_caption, use_column_width=True, clamp=True)

        # Показываем перекрашенные версии
        cols = st.columns(min(len(colors), 4))
        for idx, color in enumerate(colors):
            if idx < len(cols):
                with cols[idx]:
                    if mask_mode == "Автоматический":
                        recolored = recolor_image_lab_auto(
                            img,
                            color,
                            strength,
                            hue_tolerance,
                            blur_kernel,
                            morph_iterations,
                            use_kmeans,
                            kmeans_clusters,
                            use_adaptive_strength,
                            edge_softness,
                            center_focus,
                        )
                    else:
                        recolored = recolor_image_lab(
                            img,
                            color,
                            mask,
                            strength,
                            blur_kernel,
                            morph_iterations,
                            use_adaptive_strength,
                            edge_softness,
                            center_focus,
                        )

                    recolored_rgb = bgr_to_rgb(recolored)
                    st.image(recolored_rgb, caption=f"Цвет {idx+1}", use_column_width=True)


def results_section(
    uploaded_files,
    colors,
    strength,
    mask_mode,
    hsv_lower,
    hsv_upper,
    blur_kernel,
    morph_iterations,
    use_kmeans,
    kmeans_clusters,
    use_adaptive_strength,
    edge_softness,
    center_focus,
):
    """Секция пакетной обработки и скачивания результатов."""
    st.subheader("Обработка всех изображений")

    if st.button("Начать обработку", type="primary"):
        with st.spinner("Обработка..."):
            # Загружаем все изображения
            images = []
            for uploaded_file in uploaded_files:
                img = load_image(uploaded_file)
                images.append(img)

            # Обрабатываем
            results = []
            hue_tolerance = st.session_state.get("hue_tolerance", 15)
            
            for i, img in enumerate(images):
                for j, color in enumerate(colors):
                    if mask_mode == "Автоматический":
                        recolored = recolor_image_lab_auto(
                            img,
                            color,
                            strength,
                            hue_tolerance,
                            blur_kernel,
                            morph_iterations,
                            use_kmeans,
                            kmeans_clusters,
                            use_adaptive_strength,
                            edge_softness,
                            center_focus,
                        )
                    else:
                        bgr = img[:, :, :3] if img.shape[2] == 4 else img
                        mask = create_cloth_mask(bgr, hsv_lower, hsv_upper, blur_kernel, morph_iterations)
                        recolored = recolor_image_lab(
                            img,
                            color,
                            mask,
                            strength,
                            blur_kernel,
                            morph_iterations,
                            use_adaptive_strength,
                            edge_softness,
                            center_focus,
                        )

                    filename = f"image_{i+1}_color_{j+1}.png"
                    results.append((filename, recolored))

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
                                    mime="image/png",
                                )

            st.info("Все файлы сохранены в папку 'output/'")


def background_removal_section(uploaded_files):
    """Секция удаления фона."""
    st.subheader("Удаление фона")

    if not uploaded_files:
        st.info("Загрузите изображение для удаления фона")
        return

    # Выбор метода
    method = st.radio(
        "Метод удаления фона",
        [
            "HSV (зеленый/синий экран)",
            "GrabCut (автоматический)",
            "Авто по углам (для серых/шахматных фонов)",
            "rembg (нейросеть, требуется установка)",
        ],
        index=0,
    )

    # Настройки для HSV
    if method == "HSV (зеленый/синий экран)":
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Нижняя граница HSV**")
            h_low = st.slider("H низ", 0, 180, 35, key="h_low_bg")
            s_low = st.slider("S низ", 0, 255, 40, key="s_low_bg")
            v_low = st.slider("V низ", 0, 255, 40, key="v_low_bg")
        with col2:
            st.markdown("**Верхняя граница HSV**")
            h_high = st.slider("H верх", 0, 180, 85, key="h_high_bg")
            s_high = st.slider("S верх", 0, 255, 255, key="s_high_bg")
            v_high = st.slider("V верх", 0, 255, 255, key="v_high_bg")

        invert = st.checkbox("Инвертировать маску (удалить все, кроме диапазона)", value=False)

    # Настройки для rembg
    if method == "rembg (нейросеть, требуется установка)":
        alpha_matting = st.checkbox(
            "Alpha matting (мягкие границы)",
            value=True,
            help="Использовать маттинг для плавных переходов"
        )
        if alpha_matting:
            fg_threshold = st.slider(
                "Порог переднего плана",
                0, 255, 240,
                help="Пиксели выше этого порога считаются передним планом"
            )
            bg_threshold = st.slider(
                "Порог фона",
                0, 255, 10,
                help="Пиксели ниже этого порога считаются фоном"
            )
        else:
            fg_threshold = 240
            bg_threshold = 10

    # Обработка первого изображения для предпросмотра
    img = load_image(uploaded_files[0])
    bgr = img[:, :, :3] if img.shape[2] == 4 else img

    if st.button("Удалить фон", type="primary"):
        with st.spinner("Обработка..."):
            if method == "HSV (зеленый/синий экран)":
                result = remove_background_hsv(
                    bgr,
                    hsv_lower=(h_low, s_low, v_low),
                    hsv_upper=(h_high, s_high, v_high),
                    invert=invert,
                )
            elif method == "GrabCut (автоматический)":
                result = remove_background_grabcut(bgr)
            elif method == "Авто по углам (для серых/шахматных фонов)":
                result = remove_background_by_corners(bgr)
            else:  # rembg
                try:
                    result = remove_background_rembg(
                        bgr,
                        alpha_matting=alpha_matting,
                        alpha_matting_foreground_threshold=fg_threshold,
                        alpha_matting_background_threshold=bg_threshold,
                    )
                except ImportError as e:
                    st.error(str(e))
                    st.info("Установите rembg: `pip install rembg`")
                    return
                except Exception as e:
                    st.error(f"Ошибка: {e}")
                    return

            # Конвертация для отображения
            result_rgb = bgr_to_rgb(result)

            # Показываем результат
            col1, col2 = st.columns(2)
            with col1:
                st.image(bgr_to_rgb(bgr), caption="Оригинал", use_column_width=True)
            with col2:
                st.image(result_rgb, caption="Результат (с прозрачностью)", use_column_width=True)

            # Кнопка скачивания
            buf = io.BytesIO()
            # Конвертируем в PIL с альфа-каналом
            if result.shape[2] == 4:
                # RGBA
                pil_img = Image.fromarray(result_rgb, "RGBA")
            else:
                pil_img = Image.fromarray(result_rgb, "RGB")
            pil_img.save(buf, format="PNG")
            st.download_button(
                label="Скачать изображение с прозрачным фоном",
                data=buf.getvalue(),
                file_name="background_removed.png",
                mime="image/png",
            )


def main_content(
    colors,
    strength,
    mask_mode,
    hsv_lower,
    hsv_upper,
    blur_kernel,
    morph_iterations,
    use_kmeans,
    kmeans_clusters,
    use_adaptive_strength,
    edge_softness,
    center_focus,
):
    """Основной контент приложения."""
    st.header("Загрузка изображений")

    uploaded_files = st.file_uploader(
        "Выберите изображения",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        # Создаем вкладки
        tab1, tab2, tab3 = st.tabs(["Перекраска", "Результаты", "Удаление фона"])

        with tab1:
            if colors:
                preview_section(
                    uploaded_files,
                    colors,
                    strength,
                    mask_mode,
                    hsv_lower,
                    hsv_upper,
                    blur_kernel,
                    morph_iterations,
                    use_kmeans,
                    kmeans_clusters,
                    use_adaptive_strength,
                    edge_softness,
                    center_focus,
                )
            else:
                st.warning("Выберите хотя бы один цвет для перекраски в боковой панели")

        with tab2:
            if colors:
                results_section(
                    uploaded_files,
                    colors,
                    strength,
                    mask_mode,
                    hsv_lower,
                    hsv_upper,
                    blur_kernel,
                    morph_iterations,
                    use_kmeans,
                    kmeans_clusters,
                    use_adaptive_strength,
                    edge_softness,
                    center_focus,
                )
            else:
                st.warning("Выберите хотя бы один цвет для перекраски в боковой панели")

        with tab3:
            background_removal_section(uploaded_files)

    else:
        st.info("Загрузите изображения для начала работы")


def run():
    """Запуск Streamlit приложения."""
    st.set_page_config(
        page_title="Перекраска одежды",
        page_icon="🎨",
        layout="wide",
    )

    st.title("🎨 Приложение для перекраски одежды")
    st.markdown(
        """
        Перекрашивает одежду на изображениях с сохранением теней, бликов и прозрачности.
        Использует LAB color blending для естественного результата.
        """
    )

    # Сайдбар
    (
        colors,
        strength,
        mask_mode,
        hsv_lower,
        hsv_upper,
        blur_kernel,
        morph_iterations,
        use_kmeans,
        kmeans_clusters,
        use_adaptive_strength,
        edge_softness,
        center_focus,
    ) = create_sidebar()

    # Основной контент
    main_content(
        colors,
        strength,
        mask_mode,
        hsv_lower,
        hsv_upper,
        blur_kernel,
        morph_iterations,
        use_kmeans,
        kmeans_clusters,
        use_adaptive_strength,
        edge_softness,
        center_focus,
    )

    # Информация о приложении
    with st.expander("ℹ️ О приложении"):
        st.markdown(
            """
            ### Технологии
            - **OpenCV** и **NumPy** для обработки изображений
            - **LAB color blending** для естественной перекраски
            - **Streamlit** для веб-интерфейса
            - **rembg** (опционально) для удаления фона нейросетью

            ### Особенности
            - Сохраняет альфа-канал и прозрачность
            - Сохраняет тени и блики через нормализацию яркости
            - Автоматическое определение ткани по HSV диапазону
            - K-Means кластеризация для точного определения цвета
            - Морфологическая обработка и размытие для чётких границ
            - Адаптивная сила перекраски для плавных переходов
            - Поддержка нескольких изображений и цветов

            ### Алгоритм
            1. Создание маски ткани (автоматически или вручную по HSV диапазону)
            2. K-Means кластеризация для определения доминирующего цвета (опционально)
            3. Морфологическая обработка и размытие маски
            4. Конвертация в LAB цветовое пространство
            5. Расчет коэффициента blending с учетом яркости и насыщенности
            6. Изменение A/B каналов относительно целевого цвета
            7. Сохранение L канала (яркости) неизменным
            """
        )

    # Пример использования
    with st.expander("📋 Пример кода"):
        st.code(
            """
# Базовое использование
from recolor import recolor_image_lab, hex_to_bgr
import cv2

# Загружаем изображение
img = cv2.imread("dress.png", cv2.IMREAD_UNCHANGED)

# Целевой цвет (красный)
target_color = hex_to_bgr("#FF0000")

# Перекрашиваем с настройками
result = recolor_image_lab(
    img,
    target_color,
    blur_kernel=9,           # Размытие маски
    morph_iterations=1,      # Морфология
    use_adaptive_strength=True,  # Адаптивная сила
    edge_softness=0.5,       # Мягкость краёв
)

# Сохраняем
cv2.imwrite("result.png", result)
"""
        )

    st.markdown("---")
    st.caption("Приложение для перекраски одежды | LAB Color Blending")