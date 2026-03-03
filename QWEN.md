# Recolor App – Проект

## Обзор проекта

**Recolor App** — это веб-приложение на Streamlit для перекраски объектов (одежды, волос, тканей) на изображениях с использованием LAB color blending. Приложение сохраняет альфа-канал, прозрачность, тени и блики, обеспечивая естественный результат перекраски.

### Ключевые возможности

- **Два режима маски**:
  - **Автоматический**: Определяет доминирующий цвет объекта по Hue с опцией K-Means кластеризации
  - **Ручной (HSV)**: Классический режим с настройкой HSV диапазона
- **LAB Color Blending**: Изменение A/B каналов без изменения яркости (L) для сохранения теней и бликов
- **Работа с прозрачностью**: Полная поддержка альфа-канала, корректная обработка PNG
- **Пакетная обработка**: Одновременная обработка нескольких изображений с несколькими цветами
- **Удаление фона**: HSV, GrabCut, авто по углам, **rembg (нейросеть)**
- **Морфологическая обработка**: Dilate/erode для чётких границ маски
- **Адаптивная сила перекраски**: Плавные переходы от центра к краям объекта

### Технологии

- **Python** 3.8+
- **OpenCV** 4.8.1+ — обработка изображений, K-Means кластеризация
- **NumPy** 1.24.3+ — числовые операции
- **Streamlit** 1.28.1+ — веб-интерфейс
- **Pillow** 10.1.0+ — работа с изображениями
- **rembg** 2.0.50+ (опционально) — удаление фона нейросетью U^2-Net
- **onnxruntime** 1.16.0+ (опционально) — выполнение ONNX моделей для rembg

---

## Структура проекта

```
F:\pycode\
├── app.py                      # Точка входа (Streamlit), реэкспорт из recolor
├── requirements.txt            # Зависимости Python
├── README.md                   # Документация
├── LICENSE                     # MIT License
├── recolor.py                  # Скрипт перекраски через LAB (демо)
├── recolorHSV.py               # Скрипт перекраски через HSV shift (демо)
├── recolor/                    # Основной пакет
│   ├── __init__.py
│   ├── core.py                 # Функции перекраски (LAB blending)
│   ├── utils.py                # Вспомогательные функции (цвета, маски, загрузка)
│   └── gui.py                  # Streamlit интерфейс
├── img/                        # Примеры изображений (опционально)
├── output/                     # Папка для результатов (игнорируется git)
├── Платье 1/                   # Примеры изображений
├── Причёска 1 коса чёлка/      # Примеры изображений
├── сарафан/                    # Примеры изображений
└── __pycache__/                # Byte-compiled файлы (игнорируется git)
```

---

## Модули

### `recolor.core`

Основные функции перекраски:

| Функция | Описание |
|---------|----------|
| `recolor_image_lab()` | Перекрашивает изображение с LAB blending (ручная маска). Поддерживает `blur_kernel`, `morph_iterations`, `use_adaptive_strength` |
| `recolor_image_lab_auto()` | Перекрашивает с автоматическим определением маски. Поддерживает K-Means кластеризацию, `use_kmeans`, `kmeans_clusters` |
| `process_multiple_images()` | Пакетная обработка нескольких изображений |
| `apply_adaptive_strength()` | Создаёт адаптивную карту силы перекраски с плавными переходами |

### `recolor.utils`

Вспомогательные функции:

| Функция | Описание |
|---------|----------|
| `hex_to_bgr()` | Конвертация HEX (#RRGGBB) → BGR |
| `rgb_to_bgr()` | Конвертация RGB → BGR |
| `create_cloth_mask()` | Создание маски по HSV диапазону. Параметры: `blur_kernel`, `morph_iterations` |
| `create_auto_mask()` | Авто-маска с K-Means опцией. Параметры: `use_kmeans`, `kmeans_clusters`, `hue_tolerance` |
| `load_image()` | Загрузка изображений (файл или Streamlit UploadedFile) |
| `bgr_to_rgb()` | Конвертация BGR → RGB для отображения |
| `remove_background_hsv()` | Удаление фона по HSV диапазону (зелёный/синий экран) |
| `remove_background_grabcut()` | Удаление фона алгоритмом GrabCut |
| `remove_background_by_corners()` | Удаление фона по цвету углов |
| `remove_background_rembg()` | Удаление фона нейросетью U^2-Net (требуется `rembg`) |
| `_get_dominant_hue_kmeans()` | Внутренняя функция K-Means кластеризации для определения доминирующего оттенка |

### `recolor.gui`

Streamlit интерфейс:

| Функция | Описание |
|---------|----------|
| `run()` | Запуск приложения |
| `create_sidebar()` | Создание панели настроек (возвращает 12 параметров) |
| `main_content()` | Основной контент (загрузка, вкладки) |
| `preview_section()` | Предпросмотр с маской и перекрашенными версиями |
| `results_section()` | Пакетная обработка и скачивание |
| `background_removal_section()` | Удаление фона (включая rembg) |

---

## Запуск и разработка

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Запуск приложения

```bash
streamlit run app.py
```

Приложение откроется по адресу `http://localhost:8501`.

### Прямой запуск скриптов

```bash
# LAB перекраска (демо)
python recolor.py

# HSV shift перекраска (демо)
python recolorHSV.py
```

---

## Алгоритм перекраски

### Автоматический режим маски

1. **Определение доминирующего цвета**:
   - Конвертация BGR → HSV
   - Анализ непрозрачных пикселей (альфа-канал > 0)
   - **Гистограмма по Hue** (по умолчанию) или **K-Means кластеризация** (опционально)
   - Расширение диапазона на `hue_tolerance` (по умолчанию 15°)

2. **Построение маски**:
   - Пороговая фильтрация `cv2.inRange`
   - Учёт альфа-канала
   - **Морфологическая обработка**: dilate/erode (`morph_iterations`)
   - Размытие GaussianBlur (`blur_kernel`)

### LAB Color Blending

1. **Конвертация в LAB**: BGR → LAB (float32), разделение на L, A, B
2. **Нормализация яркости**: `shadow_weight = 1.2 - L / 255.0`
3. **Расчёт blending**:
   - **Базовый режим**: `blend_strength = mask * shadow_weight * strength`
   - **Адаптивный режим**: `apply_adaptive_strength()` создаёт карту с плавными переходами
4. **Изменение каналов**:
   ```
   A_new = A + (A_target - 128) * blend_strength
   B_new = B + (B_target - 128) * blend_strength
   ```
5. **Обратное преобразование**: LAB → BGR, восстановление альфа-канала

### Коррекция ахроматических цветов

Для чёрного/белого/серого добавляется смещение:
- **Чёрный** (L < 50): A-30, B-40
- **Белый** (L > 200): A+30, B+20
- **Серый**: A+25, B-25

### Адаптивная сила перекраски

Функция `apply_adaptive_strength()` создаёт плавные переходы:
- **edge_softness**: Градиент от центра к краям (0.0-1.0)
- **center_focus**: Усиление центра объекта (виньетка наоборот)

---

## Конвенции разработки

### Стиль кода

- **Типизация**: Аннотации типов для функций (`typing.List`, `typing.Tuple`, `typing.Optional`)
- **Docstrings**: Google-style docstrings с описанием Args и Returns
- **Именование**:
  - Функции: `snake_case`
  - Переменные: `snake_case`
  - Константы: `UPPER_CASE`

### Структура модулей

```python
"""
Краткое описание модуля.
"""

import ...
from typing import ...


def function_name(arg1: type, arg2: type) -> ReturnType:
    """
    Описание функции.

    Args:
        arg1: Описание аргумента 1
        arg2: Описание аргумента 2

    Returns:
        Описание возвращаемого значения
    """
    ...
```

### Обработка изображений

- Все изображения в формате **BGR** (OpenCV convention)
- Альфа-канал обрабатывается отдельно, сохраняется при перекраске
- Маски в формате **float32** от 0.0 до 1.0
- Размытие масок: `cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)`
- Морфология: `cv2.dilate()` / `cv2.erode()` с ядром 3×3

---

## Форматы файлов

### Входные изображения

- PNG (с альфа-каналом или без)
- JPG, JPEG
- BMP
- TIFF

### Выходные изображения

- PNG с сохранением альфа-канала
- Сохранение в папку `output/`

---

## Известные ограничения

1. **Ахроматические цвета**: Чёрный/белый требуют увеличенного смещения для заметности
2. **HSV диапазон**: Ручной режим требует подбора диапазона для каждого типа объекта
3. **Автоматическая маска**: Может ошибаться при сложном фоне или нескольких доминирующих цветах
4. **rembg**: Требуется установка дополнительных пакетов (`rembg`, `onnxruntime`)

---

## Улучшения (версия 2.0)

### Реализованные улучшения

| Улучшение | Описание | Параметры |
|-----------|----------|-----------|
| **Морфология маски** | Dilate/erode для чётких границ | `morph_iterations` (0-3) |
| **Настройка blur_kernel** | Размер ядра размытия маски | `blur_kernel` (1-21, нечётное) |
| **K-Means кластеризация** | Точное определение доминирующего цвета | `use_kmeans`, `kmeans_clusters` |
| **Адаптивная сила** | Плавные переходы от центра к краям | `use_adaptive_strength`, `edge_softness`, `center_focus` |
| **rembg** | Удаление фона нейросетью U^2-Net | `remove_background_rembg()` |

### Новые параметры функций

```python
# recolor_image_lab
recolor_image_lab(
    image,
    target_bgr,
    mask=None,
    strength_multiplier=1.0,
    blur_kernel=9,           # NEW
    morph_iterations=1,      # NEW
    use_adaptive_strength=False,  # NEW
    edge_softness=0.5,       # NEW
    center_focus=True,       # NEW
)

# recolor_image_lab_auto
recolor_image_lab_auto(
    image,
    target_bgr,
    strength_multiplier=1.0,
    hue_tolerance=15,
    blur_kernel=9,           # NEW
    morph_iterations=1,      # NEW
    use_kmeans=False,        # NEW
    kmeans_clusters=3,       # NEW
    use_adaptive_strength=False,  # NEW
    edge_softness=0.5,       # NEW
    center_focus=True,       # NEW
)
```

---

## Полезные команды

```bash
# Проверка установленных версий
pip show opencv-python numpy streamlit pillow rembg

# Запуск с указанием порта
streamlit run app.py --server.port 8502

# Отладка
streamlit run app.py --server.headless true

# Установка rembg (опционально)
pip install rembg onnxruntime
```
