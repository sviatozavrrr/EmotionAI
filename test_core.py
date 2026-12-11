from pathlib import Path
import argparse
import json

from core.image_processor import (
    load_image,
    draw_face_boxes,
    save_image
)

from core.emotion_analyzer import EmotionAnalyzer
from core.constants import EMOTION_LABELS


BASE_DIR = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser(
        description="EmotionAI Core Test"
    )

    parser.add_argument(
        "image",
        nargs="?",
        default=str(
            BASE_DIR / "data" /
            "test_images" / "test.jpg"
        ),
        help="Шлях до фотографії"
    )

    parser.add_argument(
        "--detector",
        default="opencv",
        help="Алгоритм виявлення облич"
    )

    args = parser.parse_args()

    print("\n=== EmotionAI Core Test ===")

    try:

        # 1. Завантаження зображення
        image = load_image(args.image)

        height, width = image.shape[:2]

        print(f"Файл: {args.image}")
        print(f"Розмір: {width} x {height}")

        # 2. Створення аналізатора
        analyzer = EmotionAnalyzer(
            detector_backend=args.detector
        )

        print("\nВиконується аналіз...")

        # 3. Аналіз зображення
        result = analyzer.analyze(image)

        print(
            f"\nЗнайдено облич: "
            f"{result['face_count']}"
        )

        if result["face_count"] == 0:
            print(
                "На фотографії не знайдено "
                "жодного обличчя."
            )

        # 4. Виведення результатів
        for face in result["faces"]:

            print(
                f"\n=== Обличчя "
                f"{face['id']} ==="
            )

            print(
                "Домінантний вираз:",
                face["dominant_emotion_ua"]
            )

            print(
                f"Оцінка: {face['score']:.2f}%"
            )

            print("\nУсі категорії:")

            sorted_emotions = sorted(
                face["emotions"].items(),
                key=lambda item: item[1],
                reverse=True
            )

            for emotion, score in sorted_emotions:

                label = EMOTION_LABELS.get(
                    emotion,
                    emotion
                )

                print(
                    f"{label:15} "
                    f"{score:7.2f}%"
                )

            print(
                "\nКоординати:",
                face["region"]
            )

        print(
            f"\nЧас аналізу: "
            f"{result['processing_time']:.3f} с"
        )

        # 5. Малювання рамок
        annotated = draw_face_boxes(
            image,
            result["faces"]
        )

        # 6. Збереження зображення
        output_dir = BASE_DIR / "output"

        stem = Path(args.image).stem

        output_path = save_image(
            annotated,
            output_dir / f"{stem}_result.png"
        )

        # 7. Збереження результатів у JSON
        json_path = (
            output_dir / f"{stem}_result.json"
        )

        with json_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(
            f"\nЗображення збережено: "
            f"{output_path}"
        )

        print(
            f"JSON збережено: "
            f"{json_path}"
        )

    except (ValueError, OSError) as error:

        print(f"\nПомилка: {error}")

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())