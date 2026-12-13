from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from functools import lru_cache

from core.constants import (
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    MAX_IMAGE_PIXELS,
    EMOTION_COLORS,
    EMOTION_LABELS
)


def validate_file(filename: str, file_size: int) -> None:
    """Перевірка формату та розміру файлу."""

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Непідтримуваний формат. "
            "Використовуйте JPG, JPEG, PNG або WEBP."
        )

    if file_size == 0:
        raise ValueError("Файл порожній.")

    if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(
            f"Розмір файлу перевищує "
            f"{MAX_FILE_SIZE_MB} МБ."
        )


def decode_image(
    file_bytes: bytes,
    filename: str
) -> np.ndarray:
    """Перетворення байтів файлу на зображення BGR."""

    validate_file(filename, len(file_bytes))

    try:
        with Image.open(BytesIO(file_bytes)) as source:

            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError(
                    "Вміст файлу не відповідає "
                    "підтримуваному формату."
                )

            width, height = source.size

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "Зображення має надто "
                    "велику роздільну здатність."
                )

            # Врахування орієнтації фотографії
            source = ImageOps.exif_transpose(source)

            # Перетворення до трьох каналів RGB
            rgb_image = np.array(
                source.convert("RGB")
            )

    except ValueError:
        raise

    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(
            "Не вдалося прочитати зображення."
        ) from error

    # RGB -> BGR для OpenCV та DeepFace
    return cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2BGR
    )


def load_image(image_path: str | Path) -> np.ndarray:
    """Завантаження зображення з диска."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Файл не знайдено: {path}"
        )

    validate_file(path.name, path.stat().st_size)

    return decode_image(
        path.read_bytes(),
        path.name
    )


@lru_cache(maxsize=32)
def get_label_font(size: int):
    """Завантаження шрифту з підтримкою кирилиці."""

    font_paths = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf"
    ]

    for font_path in font_paths:
        try:
            return ImageFont.truetype(
                font_path,
                size
            )
        except OSError:
            continue

    return ImageFont.load_default()


def draw_face_boxes(
    image: np.ndarray,
    faces: list[dict],
    selected_id: int | None = None
) -> np.ndarray:
    """Рамки, українські підписи та виділення облич."""

    result = image.copy()

    if not faces:
        return result

    height, width = result.shape[:2]

    # Адаптація до розміру фотографії
    thickness = max(2, round(max(width, height) / 400))
    font_size = max(12, round(max(width, height) / 65))
    padding = max(3, font_size // 4)

    font = get_label_font(font_size)

    # Перетворення BGR -> RGB
    pil_image = Image.fromarray(
        cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(pil_image)

    # Вибране обличчя малюємо останнім
    ordered_faces = sorted(
        faces,
        key=lambda face: face["id"] == selected_id
    )

    for face in ordered_faces:

        region = face["region"]

        x = int(region["x"])
        y = int(region["y"])
        w = int(region["w"])
        h = int(region["h"])

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(width - 1, x + w - 1)
        y2 = min(height - 1, y + h - 1)

        if x2 <= x1 or y2 <= y1:
            continue

        emotion = face["dominant_emotion"]

        emotion_ua = EMOTION_LABELS.get(
            emotion,
            emotion
        )

        score = face["score"]

        # BGR -> RGB
        b, g, r = EMOTION_COLORS.get(
            emotion,
            (255, 255, 255)
        )

        color = (r, g, b)

        is_selected = (
            face["id"] == selected_id
        )

        # Додаткова жовта рамка
        if is_selected:

            offset = thickness + 3

            draw.rectangle(
                (
                    max(0, x1 - offset),
                    max(0, y1 - offset),
                    min(width - 1, x2 + offset),
                    min(height - 1, y2 + offset)
                ),
                outline=(250, 204, 21),
                width=thickness + 1
            )

        # Основна кольорова рамка
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=thickness
        )

        label = (
            f"№{face['id']} "
            f"{emotion_ua}: {score:.1f}%"
        )

        # Визначаємо розмір підпису
        left, top, right, bottom = draw.textbbox(
            (0, 0),
            label,
            font=font
        )

        text_width = right - left
        text_height = bottom - top

        box_width = text_width + 2 * padding
        box_height = text_height + 2 * padding

        # Не дозволяємо підпису вийти
        # за межі фотографії
        label_x = max(
            0,
            min(x1, width - box_width)
        )

        label_y = (
            y1 - box_height - thickness
        )

        if label_y < 0:
            label_y = min(
                y1 + thickness,
                max(0, height - box_height)
            )

        # Темний фон під текстом
        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + box_width,
                label_y + box_height
            ),
            fill=(15, 23, 42)
        )

        # Білий контрастний текст
        draw.text(
            (
                label_x + padding - left,
                label_y + padding - top
            ),
            label,
            font=font,
            fill=(255, 255, 255)
        )

    # RGB -> BGR
    return cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR
    )


def save_image(
    image: np.ndarray,
    output_path: str | Path
) -> Path:
    """Збереження результату на диск."""

    path = Path(output_path)

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Непідтримуваний формат збереження."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success, encoded = cv2.imencode(
        extension,
        image
    )

    if not success:
        raise IOError(
            "Не вдалося зберегти зображення."
        )

    path.write_bytes(encoded.tobytes())

    return path