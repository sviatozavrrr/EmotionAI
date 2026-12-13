import argparse
import json
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import pandas as pd
import numpy as np

from core.emotion_analyzer import EmotionAnalyzer

from evaluation.dataset_loader import (
    load_dataset,
    pixels_to_image,
    get_label,
    DEFAULT_DATASET_PATH
)

from evaluation.metrics import calculate_metrics


BASE_DIR = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        description="EmotionAI FER2013 evaluation"
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH)
    )

    parser.add_argument(
        "--split",
        choices=["PublicTest", "PrivateTest"],
        default="PrivateTest"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    dataset = load_dataset(
        path=args.dataset,
        split=args.split,
        limit=args.limit,
        seed=args.seed
    )

    # FER2013 вже містить вирізані обличчя
    analyzer = EmotionAnalyzer(
        detector_backend="skip"
    )

    run_name = (
        f"fer2013_{args.split}_"
        f"{len(dataset)}_seed{args.seed}"
    )

    output_dir = (
        BASE_DIR / "results" / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=== EmotionAI Evaluation ===")
    print("Вибірка:", args.split)
    print("Зображень:", len(dataset))

    print("Прогрів моделі...")

    analyzer.analyze(
        pixels_to_image(
            dataset.iloc[0]["pixels"]
        )
    )

    rows = []

    start_time = perf_counter()

    for index, row in enumerate(
        dataset.itertuples(index=False),
        start=1
    ):

        true_label = get_label(
            row.emotion
        )

        record = {
            "sample_id": row.sample_id,
            "true_label": true_label,
            "predicted_label": None,
            "score": None,
            "processing_time": None,
            "status": "error",
            "correct": False
        }

        try:

            image = pixels_to_image(
                row.pixels
            )

            result = analyzer.analyze(
                image
            )

            if result["face_count"] != 1:

                record["status"] = "no_prediction"

            else:

                face = result["faces"][0]

                predicted = face[
                    "dominant_emotion"
                ]

                record.update({
                    "predicted_label": predicted,
                    "score": face["score"],
                    "processing_time":
                        result["processing_time"],
                    "status": "success",
                    "correct":
                        predicted == true_label
                })

                for emotion, score in (
                    face["emotions"].items()
                ):

                    record[
                        f"score_{emotion}"
                    ] = score

        except Exception as error:

            record["error"] = str(error)

        rows.append(record)

        if index % 50 == 0 or index == len(dataset):

            correct = sum(
                item["correct"]
                for item in rows
            )

            print(
                f"{index}/{len(dataset)} | "
                f"Правильно: {correct} | "
                f"Поточна частка: "
                f"{correct / index * 100:.2f}%"
            )

            # Проміжне збереження
            pd.DataFrame(rows).to_csv(
                output_dir / "predictions.csv",
                index=False,
                encoding="utf-8-sig"
            )

    elapsed = perf_counter() - start_time

    df = pd.DataFrame(rows)

    successful = df[
        df["status"] == "success"
    ]

    summary = {
        "dataset": str(args.dataset),
        "split": args.split,
        "seed": args.seed,
        "deepface_version": version("deepface"),
        "total_samples": len(df),
        "successful_predictions":
            len(successful),
        "failed_predictions":
            len(df) - len(successful),
        "coverage":
            len(successful) / len(df),
        "overall_accuracy":
            float(df["correct"].mean()),
        "total_time": elapsed
    }

    if not successful.empty:

        metrics = calculate_metrics(
            successful["true_label"].tolist(),
            successful["predicted_label"].tolist(),
            output_dir
        )

        summary["classification_metrics"] = (
            metrics
        )

        times = successful[
            "processing_time"
        ].astype(float)

        summary["mean_time"] = float(
            times.mean()
        )

        summary["median_time"] = float(
            times.median()
        )

        summary["std_time"] = float(
            np.std(times, ddof=0)
        )

    with (
        output_dir / "evaluation_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n=== Результати ===")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print(
        "\nРезультати збережено:",
        output_dir
    )


if __name__ == "__main__":
    main()