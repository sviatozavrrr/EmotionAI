import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import f1_score

from core.emotion_analyzer import EmotionAnalyzer

from evaluation.dataset_loader import (
    load_dataset,
    pixels_to_image,
    get_label,
    LABELS
)


BASE_DIR = Path(__file__).resolve().parents[1]


def transform_image(
    image,
    condition,
    seed
):

    if condition == "original":

        return image.copy()

    if condition == "dark":

        return np.clip(
            image.astype(np.float32) * 0.5,
            0,
            255
        ).astype(np.uint8)

    if condition == "bright":

        return np.clip(
            image.astype(np.float32) * 1.5,
            0,
            255
        ).astype(np.uint8)

    if condition == "blur":

        return cv2.GaussianBlur(
            image,
            (5, 5),
            1.5
        )

    if condition == "noise":

        rng = np.random.default_rng(seed)

        noise = rng.normal(
            0,
            20,
            image.shape[:2]
        )[:, :, None]

        return np.clip(
            image.astype(np.float32) + noise,
            0,
            255
        ).astype(np.uint8)

    if condition == "low_resolution":

        small = cv2.resize(
            image,
            (24, 24),
            interpolation=cv2.INTER_AREA
        )

        return cv2.resize(
            small,
            (48, 48),
            interpolation=cv2.INTER_LINEAR
        )

    raise ValueError(
        f"Невідома умова: {condition}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=500
    )

    args = parser.parse_args()

    dataset = load_dataset(
        split="PrivateTest",
        limit=args.limit,
        seed=42
    )

    analyzer = EmotionAnalyzer(
        detector_backend="skip"
    )

    conditions = [
        "original",
        "dark",
        "bright",
        "blur",
        "noise",
        "low_resolution"
    ]

    analyzer.analyze(
        pixels_to_image(
            dataset.iloc[0]["pixels"]
        )
    )

    rows = []

    output_dir = (
        BASE_DIR / "results" / "robustness"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for condition in conditions:

        print(
            f"\n=== Умова: {condition} ==="
        )

        for index, row in enumerate(
            dataset.itertuples(index=False),
            start=1
        ):

            truth = get_label(row.emotion)

            record = {
                "sample_id": row.sample_id,
                "condition": condition,
                "true_label": truth,
                "predicted_label": None,
                "correct": False,
                "status": "error"
            }

            try:

                image = pixels_to_image(
                    row.pixels
                )

                modified = transform_image(
                    image,
                    condition,
                    seed=int(row.sample_id) + 42
                )

                result = analyzer.analyze(
                    modified
                )

                if result["face_count"] == 1:

                    prediction = result["faces"][0][
                        "dominant_emotion"
                    ]

                    record.update({
                        "predicted_label": prediction,
                        "correct": truth == prediction,
                        "status": "success"
                    })

            except Exception as error:

                record["error"] = str(error)

            rows.append(record)

            if index % 50 == 0:

                print(
                    f"{index}/{len(dataset)}"
                )

        pd.DataFrame(rows).to_csv(
            output_dir / "robustness_raw.csv",
            index=False,
            encoding="utf-8-sig"
        )

    df = pd.DataFrame(rows)

    summary_rows = []

    for condition in conditions:

        group = df[
            df["condition"] == condition
        ]

        successful = group[
            group["status"] == "success"
        ]

        macro_f1 = None

        if not successful.empty:

            macro_f1 = f1_score(
                successful["true_label"],
                successful["predicted_label"],
                labels=LABELS,
                average="macro",
                zero_division=0
            )

        summary_rows.append({
            "condition": condition,
            "samples": len(group),
            "accuracy":
                group["correct"].mean(),
            "macro_f1": macro_f1,
            "coverage":
                len(successful) / len(group)
        })

    summary = pd.DataFrame(
        summary_rows
    )

    baseline = summary.loc[
        summary["condition"] == "original",
        "accuracy"
    ].iloc[0]

    summary["accuracy_drop_pp"] = (
        baseline - summary["accuracy"]
    ) * 100

    summary.to_csv(
        output_dir / "robustness_summary.csv",
        index=False
    )

    labels_ua = [
        "Оригінал",
        "Затемнення",
        "Освітлення",
        "Розмиття",
        "Шум",
        "24×24"
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.bar(
        labels_ua,
        summary["accuracy"] * 100
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%"
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel(
        "Accuracy, %"
    )

    ax.set_title(
        "Вплив якості зображення "
        "на класифікацію"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "robustness_chart.png",
        dpi=300
    )

    plt.close(fig)

    print(
        summary.to_string(index=False)
    )


if __name__ == "__main__":
    main()