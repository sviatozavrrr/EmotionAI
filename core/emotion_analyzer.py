from time import perf_counter

import numpy as np

from deepface import DeepFace

from core.constants import (
    EMOTION_LABELS,
    DEFAULT_DETECTOR
)


class EmotionAnalyzer:
    """Модуль класифікації мімічних виразів."""

    def __init__(
        self,
        detector_backend: str = DEFAULT_DETECTOR
    ):
        self.detector_backend = detector_backend


    def analyze(self, image: np.ndarray) -> dict:
        """Аналіз усіх виявлених облич."""

        if (
            not isinstance(image, np.ndarray)
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Очікується непорожнє "
                "8-бітне BGR-зображення."
            )

        start_time = perf_counter()

        try:
            raw_results = DeepFace.analyze(
                img_path=image,
                actions=["emotion"],
                detector_backend=self.detector_backend,
                enforce_detection=True,
                align=True,
                silent=True
            )

        except ValueError as error:

            # Відсутність обличчя — окремий випадок
            if "face could not be detected" in str(error).lower():

                return {
                    "face_count": 0,
                    "faces": [],
                    "processing_time": (
                        perf_counter() - start_time
                    ),
                    "detector": self.detector_backend
                }

            # Інші помилки не приховуємо
            raise

        # Уніфікація формату відповіді
        if isinstance(raw_results, dict):
            raw_results = [raw_results]

        # Сортування облич зліва направо
        raw_results = sorted(
            raw_results,
            key=lambda result: (
                result["region"]["x"],
                result["region"]["y"]
            )
        )

        faces = []

        for index, result in enumerate(
            raw_results,
            start=1
        ):

            # Перетворення оцінок на звичайні float
            emotions = {
                name: float(score)
                for name, score
                in result["emotion"].items()
            }

            dominant_emotion = max(
                emotions,
                key=emotions.get
            )

            region = {
                key: int(result["region"][key])
                for key in ("x", "y", "w", "h")
            }

            face_result = {
                "id": index,

                "dominant_emotion":
                    dominant_emotion,

                "dominant_emotion_ua":
                    EMOTION_LABELS.get(
                        dominant_emotion,
                        dominant_emotion
                    ),

                "score":
                    emotions[dominant_emotion],

                "emotions": emotions,

                "region": region
            }

            faces.append(face_result)

        processing_time = (
            perf_counter() - start_time
        )

        return {
            "face_count": len(faces),
            "faces": faces,
            "processing_time": processing_time,
            "detector": self.detector_backend
        }