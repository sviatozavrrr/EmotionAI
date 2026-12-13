import argparse
import random
import platform
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from core.emotion_analyzer import EmotionAnalyzer
from core.image_processor import load_image
from core.detector_comparison import DETECTORS


BASE_DIR = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    BASE_DIR / "data" / "benchmark"
)


def main():

    parser = argparse.ArgumentParser(
        description="EmotionAI detector benchmark"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if args.repeats < 2 or args.warmup < 1:

        raise ValueError(
            "Потрібно щонайменше два повтори "
            "та один прогрів."
        )

    annotations = pd.read_csv(
        BENCHMARK_DIR / "annotations.csv"
    )

    images = []

    for row in annotations.itertuples(index=False):

        image = load_image(
            BENCHMARK_DIR / row.filename
        )

        images.append({
            "filename": row.filename,
            "image": image,
            "expected_faces":
                int(row.expected_faces)
        })

    warmup_image = next(
        (
            item["image"]
            for item in images
            if item["expected_faces"] > 0
        ),
        None
    )

    if warmup_image is None:
        raise ValueError(
            "Для прогріву потрібне обличчя."
        )

    analyzers = {
        name: EmotionAnalyzer(backend)
        for name, backend in DETECTORS.items()
    }

    output_dir = (
        BASE_DIR / "results" / "benchmark"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Прогрів усіх моделей
    print("=== Прогрів моделей ===")

    for name, analyzer in analyzers.items():

        for i in range(args.warmup):

            start = perf_counter()

            result = analyzer.analyze(
                warmup_image.copy()
            )

            elapsed = perf_counter() - start

            if result["face_count"] == 0:

                raise RuntimeError(
                    f"{name}: під час прогріву "
                    "не знайдено обличчя."
                )

            print(
                f"{name}: прогрів {i + 1}, "
                f"{elapsed:.3f} с"
            )

    jobs = [
        (item, name, repetition)
        for item in images
        for name in analyzers
        for repetition in range(
            1, args.repeats + 1
        )
    ]

    # Відтворюваний випадковий порядок
    random.Random(42).shuffle(jobs)

    rows = []
    face_rows = []

    for index, job in enumerate(
        jobs,
        start=1
    ):

        item, name, repetition = job

        image = item["image"]

        record = {
            "filename": item["filename"],
            "detector": name,
            "repetition": repetition,
            "width": image.shape[1],
            "height": image.shape[0],
            "expected_faces":
                item["expected_faces"],
            "detected_faces": None,
            "processing_time": None,
            "count_correct": False,
            "status": "error"
        }

        try:

            result = analyzers[name].analyze(
                image.copy()
            )

            record.update({
                "detected_faces":
                    result["face_count"],

                "processing_time":
                    result["processing_time"],

                "count_correct":
                    result["face_count"]
                    == item["expected_faces"],

                "status": "success"
            })

            for face in result["faces"]:

                face_rows.append({
                    "filename": item["filename"],
                    "detector": name,
                    "repetition": repetition,
                    "face_id": face["id"],
                    "expression":
                        face["dominant_emotion"],
                    "score": face["score"],
                    **face["region"]
                })

        except Exception as error:

            record["error"] = str(error)

        rows.append(record)

        print(
            f"{index}/{len(jobs)} | "
            f"{item['filename']} | "
            f"{name} | "
            f"{record['processing_time']}"
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        output_dir / "benchmark_raw.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(face_rows).to_csv(
        output_dir / "benchmark_faces.csv",
        index=False,
        encoding="utf-8-sig"
    )

    successful = df[
        df["status"] == "success"
    ]

    summary = successful.groupby(
        ["filename", "detector"]
    ).agg(
        mean_time=("processing_time", "mean"),
        median_time=("processing_time", "median"),
        std_time=("processing_time", "std"),
        min_time=("processing_time", "min"),
        max_time=("processing_time", "max"),
        mean_faces=("detected_faces", "mean"),
        successful_runs=("status", "count")
    ).reset_index()

    summary.to_csv(
        output_dir / "benchmark_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    count_results = df.groupby(
        "detector"
    ).agg(
        runs=("status", "size"),
        count_accuracy=("count_correct", "mean"),
        successful_runs=(
            "status",
            lambda values: (values == "success").sum()
        )
    ).reset_index()

    count_results.to_csv(
        output_dir / "detection_counts.csv",
        index=False
    )

    if not summary.empty:

        pivot = summary.pivot(
            index="filename",
            columns="detector",
            values="mean_time"
        )

        errors = summary.pivot(
            index="filename",
            columns="detector",
            values="std_time"
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 7),
            yerr=errors.fillna(0),
            capsize=3
        )

        ax.set_title(
            "Порівняння швидкодії детекторів"
        )

        ax.set_ylabel(
            "Середній час аналізу, с"
        )

        ax.set_xlabel("Зображення")

        ax.grid(
            axis="y",
            alpha=0.25
        )

        plt.xticks(rotation=25)

        plt.tight_layout()

        plt.savefig(
            output_dir / "benchmark_chart.png",
            dpi=300
        )

        plt.close()

    metadata = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "images": len(images),
        "random_seed": 42
    }

    with (
        output_dir / "benchmark_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n=== Зведені результати ===")
    print(summary.to_string(index=False))

    print("\n=== Збіг кількості облич ===")
    print(count_results.to_string(index=False))


if __name__ == "__main__":
    main()