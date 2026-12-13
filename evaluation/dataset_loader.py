from pathlib import Path

import cv2
import numpy as np
import pandas as pd


FER2013_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

LABELS = list(FER2013_LABELS.values())

BASE_DIR = Path(__file__).resolve().parents[1]

DEFAULT_DATASET_PATH = (
    BASE_DIR
    / "data"
    / "datasets"
    / "fer2013"
    / "fer2013.csv"
)


def load_dataset(
    path=DEFAULT_DATASET_PATH,
    split="PrivateTest",
    limit=None,
    seed=42
):
    """Завантаження вибірки FER2013."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Датасет не знайдено: {path}"
        )

    df = pd.read_csv(path)

    df.columns = (
        df.columns.str.strip().str.lower()
    )

    required = {
        "emotion",
        "pixels",
        "usage"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "CSV повинен містити стовпчики "
            "emotion, pixels та Usage."
        )

    df["usage"] = df["usage"].str.strip()

    subset = df[
        df["usage"] == split
    ].copy()

    if subset.empty:
        raise ValueError(
            f"Вибірка {split} порожня."
        )

    if not subset["emotion"].isin(
        FER2013_LABELS.keys()
    ).all():
        raise ValueError(
            "Знайдено невідомі мітки класів."
        )

    # Зберігаємо початковий номер запису
    subset["sample_id"] = subset.index

    # Відтворювана випадкова вибірка
    if limit is not None:

        if limit <= 0:
            raise ValueError(
                "limit повинен бути більше нуля."
            )

        subset = subset.sample(
            n=min(limit, len(subset)),
            random_state=seed
        )

    subset = subset.reset_index(
        drop=True
    )

    return subset


def pixels_to_image(pixels: str):
    """Перетворення рядка пікселів на BGR."""

    values = np.fromstring(
        pixels,
        dtype=np.int32,
        sep=" "
    )

    if values.size != 2304:
        raise ValueError(
            "Очікується 2304 пікселі."
        )

    if np.any(values < 0) or np.any(values > 255):
        raise ValueError(
            "Некоректні значення пікселів."
        )

    gray = values.astype(
        np.uint8
    ).reshape(48, 48)

    bgr = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2BGR
    )

    return bgr


def get_label(emotion_id: int) -> str:

    return FER2013_LABELS[
        int(emotion_id)
    ]


if __name__ == "__main__":

    dataset = load_dataset()

    print("FER2013 PrivateTest")
    print("Кількість:", len(dataset))

    counts = (
        dataset["emotion"]
        .value_counts()
        .sort_index()
    )

    for emotion_id, count in counts.items():

        print(
            get_label(emotion_id),
            count
        )

    first_image = pixels_to_image(
        dataset.iloc[0]["pixels"]
    )

    print(
        "Розмір зображення:",
        first_image.shape
    )