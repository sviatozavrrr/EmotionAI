from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.constants import (
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    MAX_IMAGE_PIXELS,
    EMOTION_COLORS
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


def draw_face_boxes(
    image: np.ndarray,
    faces: list[dict]
) -> np.ndarray:
    """Малювання рамок навколо знайдених облич."""

    result_image = image.copy()

    height, width = result_image.shape[:2]

    for face in faces:

        region = face["region"]

        x = int(region["x"])
        y = int(region["y"])
        w = int(region["w"])
        h = int(region["h"])

        # Обмеження координат межами зображення
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width - 1, x + w - 1)
        y2 = min(height - 1, y + h - 1)

        if x2 <= x1 or y2 <= y1:
            continue

        emotion = face["dominant_emotion"]

        score = face["score"]

        color = EMOTION_COLORS.get(
            emotion,
            (255, 255, 255)
        )

        # Малювання прямокутника
        cv2.rectangle(
            result_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"#{face['id']} "
            f"{emotion}: {score:.1f}%"
        )

        text_y = y1 - 10 if y1 > 25 else min(
            height - 5, y1 + 22
        )

        # Темна обводка тексту
        cv2.putText(
            result_image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            result_image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            1,
            cv2.LINE_AA
        )

    return result_image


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