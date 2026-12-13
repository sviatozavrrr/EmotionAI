from time import perf_counter
from typing import Callable

import numpy as np

from core.emotion_analyzer import EmotionAnalyzer
from core.constants import EMOTION_LABELS


DETECTORS = {
    "OpenCV": "opencv",
    "MTCNN": "mtcnn",
    "RetinaFace": "retinaface"
}


def compare_detectors(
    image: np.ndarray,
    progress_callback: Callable | None = None
) -> dict:
    """Послідовне порівняння трьох детекторів."""

    start_time = perf_counter()

    results = []
    total = len(DETECTORS)

    for index, (name, backend) in enumerate(
        DETECTORS.items(),
        start=1
    ):

        if progress_callback:
            progress_callback(
                index - 1,
                total,
                name
            )

        try:

            analyzer = EmotionAnalyzer(
                detector_backend=backend
            )

            result = analyzer.analyze(
                image.copy()
            )

            results.append({
                "detector_name": name,
                "backend": backend,
                "status": "success",
                "face_count": result["face_count"],
                "processing_time":
                    result["processing_time"],
                "faces": result["faces"]
            })

        except Exception as error:

            results.append({
                "detector_name": name,
                "backend": backend,
                "status": "error",
                "face_count": None,
                "processing_time": None,
                "faces": [],
                "error": str(error)
            })

        if progress_callback:
            progress_callback(
                index,
                total,
                name
            )

    return {
        "results": results,
        "total_time": (
            perf_counter() - start_time
        ),
        "image_width": image.shape[1],
        "image_height": image.shape[0]
    }


def create_summary_rows(
    comparison: dict
) -> list[dict]:
    """Формування зведення за детекторами."""

    rows = []

    for result in comparison["results"]:

        elapsed = result["processing_time"]

        rows.append({
            "Детектор": result["detector_name"],

            "Виявлено облич":
                result["face_count"],

            "Час аналізу, с":
                round(elapsed, 3)
                if elapsed is not None
                else None,

            "Статус":
                "Успішно"
                if result["status"] == "success"
                else "Помилка"
        })

    return rows


def create_detail_rows(
    comparison: dict
) -> list[dict]:
    """Формування детальних результатів."""

    rows = []

    for result in comparison["results"]:

        for face in result["faces"]:

            region = face["region"]

            row = {
                "Детектор":
                    result["detector_name"],

                "Обличчя":
                    face["id"],

                "Домінантний вираз":
                    face["dominant_emotion_ua"],

                "Оцінка, %":
                    round(face["score"], 4),

                "x": region["x"],
                "y": region["y"],
                "w": region["w"],
                "h": region["h"]
            }

            for emotion, label in EMOTION_LABELS.items():

                row[label] = round(
                    face["emotions"].get(
                        emotion,
                        0.0
                    ),
                    4
                )

            rows.append(row)

    return rows