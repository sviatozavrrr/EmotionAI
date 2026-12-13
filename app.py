import hashlib
import json
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from core.image_processor import (
    decode_image,
    draw_face_boxes
)

from core.emotion_analyzer import EmotionAnalyzer

from core.constants import (
    EMOTION_LABELS,
    MAX_FILE_SIZE_MB
)

from ui.charts import create_emotion_chart
from core.detector_comparison import compare_detectors
from ui.comparison_view import render_comparison


# ==========================================
# 1. КОНФІГУРАЦІЯ СТОРІНКИ
# ==========================================

st.set_page_config(
    page_title="EmotionAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. ОФОРМЛЕННЯ ІНТЕРФЕЙСУ
# ==========================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1400px;
        padding-top: 2.5rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: #1B202B;
        border: 1px solid #303849;
        border-radius: 14px;
        padding: 18px;
    }

    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: -1.5px;
        color: #F1F5F9;
        margin-bottom: 0;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        margin-bottom: 1.5rem;
    }

    .result-card {
        background-color: #1B202B;
        border: 1px solid #303849;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
    }

    .result-label {
        color: #94A3B8;
        font-size: 0.9rem;
    }

    .result-value {
        color: #818CF8;
        font-size: 2rem;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 3. СТАН ЗАСТОСУНКУ
# ==========================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "annotated_image" not in st.session_state:
    st.session_state.annotated_image = None

if "analysis_key" not in st.session_state:
    st.session_state.analysis_key = None

if "comparison" not in st.session_state:
    st.session_state.comparison = None


def clear_results():
    """Очищення попередніх результатів."""

    st.session_state.analysis = None
    st.session_state.annotated_image = None
    st.session_state.analysis_key = None
    st.session_state.comparison = None

    st.session_state.pop(
        "selected_face",
        None
    )


# ==========================================
# 4. ДОПОМІЖНІ ФУНКЦІЇ
# ==========================================

def encode_png(image):
    """Перетворення зображення на PNG-байти."""

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    if not success:
        raise ValueError(
            "Не вдалося сформувати PNG."
        )

    return encoded.tobytes()


def crop_face(image, region):
    """Виділення області окремого обличчя."""

    height, width = image.shape[:2]

    x = region["x"]
    y = region["y"]
    w = region["w"]
    h = region["h"]

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(width, x + w)
    y2 = min(height, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


# ==========================================
# 5. БІЧНА ПАНЕЛЬ
# ==========================================

with st.sidebar:

    st.title("🧠 EmotionAI")

    st.caption("Версія 0.3.0")

    st.divider()

    st.header("Налаштування")

    analysis_mode = st.radio(
    "Режим роботи",
    options=[
        "Звичайний аналіз",
        "Порівняння детекторів"
    ],
    index=0
    )

    comparison_mode = (
        analysis_mode == "Порівняння детекторів"
    )

    st.divider()

    detector_name = st.selectbox(
        "Алгоритм виявлення облич",
        options=[
            "OpenCV",
            "MTCNN",
            "RetinaFace"
        ],
        index=0,
        disabled=comparison_mode,
        help=(
            "Алгоритм, який використовується "
            "для пошуку облич на фотографії."
        )
    )

    detector_map = {
        "OpenCV": "opencv",
        "MTCNN": "mtcnn",
        "RetinaFace": "retinaface"
    }

    detector = detector_map[detector_name]

    st.caption(
        "OpenCV — рекомендований варіант "
        "для швидкого аналізу."
    )

    show_boxes = st.checkbox(
        "Показувати рамки облич",
        value=True
    )

    highlight_selected = st.checkbox(
    "Підсвічувати вибране обличчя",
    value=True,
    disabled=comparison_mode or not show_boxes
    )

    show_details = st.checkbox(
        "Показувати технічні деталі",
        value=False
    )

    st.divider()

    st.subheader("Про застосунок")

    st.write(
        "EmotionAI — система автоматичної "
        "класифікації мімічних виразів "
        "за цифровим зображенням обличчя."
    )

    st.caption(
        "Python • DeepFace • OpenCV "
        "• Streamlit • Plotly"
    )

    st.divider()

    st.info(
        "Модель класифікує видимі мімічні "
        "вирази, а не визначає достовірний "
        "внутрішній емоційний стан людини."
    )


# ==========================================
# 6. ЗАГОЛОВОК
# ==========================================

st.markdown(
    """
    <div class="hero-title">
        EmotionAI
    </div>

    <div class="hero-subtitle">
        Інтелектуальна система розпізнавання
        мімічних виразів обличчя
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. ЗАВАНТАЖЕННЯ ФОТОГРАФІЇ
# ==========================================

st.subheader("1. Завантаження зображення")

source_type = st.radio(
    "Джерело зображення",
    options=[
        "Завантажити фотографію",
        "Зробити знімок з вебкамери"
    ],
    horizontal=True
)

if source_type == "Завантажити фотографію":

    uploaded_file = st.file_uploader(
        "Оберіть фотографію для аналізу",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        accept_multiple_files=False,
        key="photo_upload",
        help=(
            f"Максимальний розмір файлу: "
            f"{MAX_FILE_SIZE_MB} МБ."
        )
    )

else:

    st.caption(
        "Дозвольте браузеру доступ до камери "
        "та зробіть фотографію."
    )

    uploaded_file = st.camera_input(
        "Знімок з вебкамери",
        key="camera_photo"
    )


if uploaded_file is None:

    clear_results()

    st.info(
        "Завантажте фотографію, щоб розпочати аналіз."
        if source_type == "Завантажити фотографію"
        else "Зробіть знімок з вебкамери, щоб розпочати аналіз."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Категорій виразів",
            "7"
        )

    with col2:
        st.metric(
            "Підтримуваних форматів",
            "4"
        )

    with col3:
        st.metric(
            "Алгоритмів детекції",
            "3"
        )

    st.stop()


# ==========================================
# 8. ДЕКОДУВАННЯ ЗОБРАЖЕННЯ
# ==========================================

file_bytes = uploaded_file.getvalue()

file_hash = hashlib.sha256(
    file_bytes
).hexdigest()

current_key = (
    source_type,
    uploaded_file.name,
    file_hash,
    analysis_mode,
    detector if not comparison_mode else "all"
)

# Не показуємо результати іншого фото
# або іншого алгоритму детекції
if st.session_state.analysis_key != current_key:
    clear_results()

try:

    image = decode_image(
        file_bytes,
        uploaded_file.name
    )

except ValueError as error:

    st.error(f"Помилка зображення: {error}")

    st.stop()


height, width = image.shape[:2]

preview_col, info_col = st.columns(
    [1, 1]
)

with preview_col:

    st.image(
        image,
        channels="BGR",
        caption="Вхідне зображення",
        use_container_width=True
    )

with info_col:

    st.markdown("#### Інформація про файл")

    st.write(
        "Назва файлу:",
        uploaded_file.name
    )

    st.write(
        "Роздільна здатність:",
        f"{width} × {height}"
    )

    st.write(
        "Розмір:",
        f"{len(file_bytes) / 1024:.1f} КБ"
    )

    st.write(
    "Детектор:",
    "Усі три детектори"
    if comparison_mode
    else detector_name
    )

    st.success(
        "Зображення готове до аналізу."
    )


# ==========================================
# 9. ЗАПУСК АНАЛІЗУ
# ==========================================

if comparison_mode:

    st.info(
        "Фотографію буде послідовно "
        "проаналізовано алгоритмами "
        "OpenCV, MTCNN та RetinaFace."
    )

    compare_button = st.button(
        "Порівняти всі детектори",
        type="primary",
        use_container_width=True
    )

    if compare_button:

        clear_results()

        progress_bar = st.progress(0)

        status_text = st.empty()

        def update_progress(
            completed,
            total,
            detector_name
        ):

            progress_bar.progress(
                completed / total
            )

            status_text.info(
                f"Детектор: {detector_name} | "
                f"Виконано {completed} з {total}"
            )

        try:

            with st.spinner(
                "Виконується порівняння..."
            ):

                comparison = compare_detectors(
                    image,
                    progress_callback=update_progress
                )

                st.session_state.comparison = (
                    comparison
                )

                st.session_state.analysis_key = (
                    current_key
                )

            status_text.success(
                "Порівняння завершено."
            )

        except Exception as error:

            clear_results()

            status_text.error(
                "Не вдалося виконати порівняння."
            )

            st.exception(error)

        finally:

            progress_bar.empty()

    if st.session_state.comparison is not None:

        render_comparison(
            image,
            st.session_state.comparison,
            Path(uploaded_file.name).stem,
            show_details=show_details
        )

    st.stop()


analyze_button = st.button(
    "🔍 Розпочати аналіз",
    type="primary",
    use_container_width=True
)

if analyze_button:

    clear_results()

    try:

        with st.spinner(
            "Виявлення облич та аналіз "
            "мімічних виразів..."
        ):

            analyzer = EmotionAnalyzer(
                detector_backend=detector
            )

            result = analyzer.analyze(
                image
            )

            annotated = draw_face_boxes(
                image,
                result["faces"]
            )

            st.session_state.analysis = result

            st.session_state.annotated_image = (
                annotated
            )

            st.session_state.analysis_key = (
                current_key
            )

    except Exception as error:

        clear_results()

        st.error(
            "Під час аналізу виникла помилка."
        )

        with st.expander(
            "Технічна інформація"
        ):
            st.exception(error)

        st.stop()


# ==========================================
# 10. ПЕРЕВІРКА РЕЗУЛЬТАТІВ
# ==========================================

result = st.session_state.analysis

if result is None:
    st.stop()

annotated = st.session_state.annotated_image

st.divider()

st.subheader("2. Результати аналізу")

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.metric(
        "Виявлено облич",
        result["face_count"]
    )

with metric2:

    st.metric(
        "Час аналізу",
        f"{result['processing_time']:.3f} с"
    )

with metric3:

    st.metric(
        "Детектор",
        detector_name
    )

if result["face_count"] == 0:

    st.warning(
        "На зображенні не знайдено "
        "жодного обличчя. Спробуйте "
        "іншу фотографію або детектор."
    )

    st.stop()


# ==========================================
# 11. ВИБІР ТА АНАЛІЗ ОБЛИЧЧЯ
# ==========================================

face_ids = [
    face["id"]
    for face in result["faces"]
]

selected_id = st.selectbox(
    "Оберіть обличчя для детального аналізу",
    options=face_ids,
    format_func=lambda face_id: (
        f"Обличчя №{face_id}"
    ),
    key="selected_face"
)

selected_face = next(
    face
    for face in result["faces"]
    if face["id"] == selected_id
)

image_col, result_col = st.columns(
    [1.15, 1]
)

with image_col:

    st.markdown(
        "#### Оброблене зображення"
    )

    if show_boxes:

        display_image = draw_face_boxes(
            image,
            result["faces"],
            selected_id=(
                selected_id
                if highlight_selected
                else None
            )
        )

    else:

        display_image = image

    st.image(
        display_image,
        channels="BGR",
        use_container_width=True
    )

    st.caption(
    "Обличчя пронумеровані зліва направо. "
    "Жовта рамка позначає вибране обличчя."
    if show_boxes and highlight_selected
    else "Обличчя пронумеровані зліва направо."
    )


with result_col:

    st.markdown(
        "#### Деталі класифікації"
    )

    face_image = crop_face(
        image,
        selected_face["region"]
    )

    portrait_col, score_col = st.columns(
        [1, 2]
    )

    with portrait_col:

        if face_image is not None:

            st.image(
                face_image,
                channels="BGR",
                use_container_width=True,
                caption=f"Обличчя №{selected_id}"
            )

        with score_col:
            st.markdown(
            f"""
<div class="result-card">
<div class="result-label">Домінантний мімічний вираз</div>
<div class="result-value">{selected_face["dominant_emotion_ua"]}</div>
<div class="result-label">Оцінка моделі</div>
<div class="result-value">{selected_face["score"]:.2f}%</div>
</div>
""",
                unsafe_allow_html=True
        )

    # Інтерактивний графік
    chart = create_emotion_chart(
        selected_face["emotions"]
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )


# ==========================================
# 12. ЗАГАЛЬНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ
# ==========================================

st.divider()

table_rows = []

for face in result["faces"]:

    row = {
        "Обличчя": f"№{face['id']}",

        "Домінантний вираз":
            face["dominant_emotion_ua"],

        "Оцінка, %":
            round(face["score"], 2)
    }

    for emotion, label in EMOTION_LABELS.items():

        row[label] = round(
            face["emotions"].get(
                emotion,
                0.0
            ),
            2
        )

    table_rows.append(row)

dataframe = pd.DataFrame(
    table_rows
)

with st.expander(
    "3. Зведені результати",
    expanded=result["face_count"] > 1
):
    st.dataframe(
        dataframe,
        hide_index=True,
        use_container_width=True
    )


# ==========================================
# 13. ЕКСПОРТ РЕЗУЛЬТАТІВ
# ==========================================

st.subheader("4. Збереження результатів")

stem = Path(
    uploaded_file.name
).stem

json_data = json.dumps(
    result,
    ensure_ascii=False,
    indent=4
)

csv_data = dataframe.to_csv(
    index=False,
    sep=";"
).encode("utf-8-sig")

download1, download2, download3 = (
    st.columns(3)
)

with download1:

    st.download_button(
        label="🖼 Завантажити PNG",
        data=encode_png(annotated),
        file_name=f"{stem}_result.png",
        mime="image/png",
        use_container_width=True
    )

with download2:

    st.download_button(
        label="📄 Завантажити JSON",
        data=json_data.encode("utf-8"),
        file_name=f"{stem}_result.json",
        mime="application/json",
        use_container_width=True
    )

with download3:

    st.download_button(
        label="📊 Завантажити CSV",
        data=csv_data,
        file_name=f"{stem}_result.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# 14. ТЕХНІЧНІ ДЕТАЛІ
# ==========================================

if show_details:

    st.divider()

    st.subheader("Технічна інформація")

    with st.expander(
        "Координати вибраного обличчя"
    ):

        st.json(
            selected_face["region"]
        )

    with st.expander(
        "Повний результат аналізу"
    ):

        st.json(result)


# ==========================================
# 15. НИЖНЯ ЧАСТИНА СТОРІНКИ
# ==========================================

st.divider()

st.caption(
    "EmotionAI v0.3.0 | "
    "Курсова робота | "
    "Система класифікації мімічних виразів"
)