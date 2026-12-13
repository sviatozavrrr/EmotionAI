import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from evaluation.dataset_loader import LABELS
from core.constants import EMOTION_LABELS


def save_confusion_matrix(
    matrix,
    labels,
    output_path,
    normalized=False
):
    """Збереження матриці помилок."""

    names = [
        EMOTION_LABELS.get(label, label)
        for label in labels
    ]

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=1 if normalized else None
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))

    ax.set_xticklabels(
        names,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(names)

    ax.set_xlabel(
        "Передбачена категорія"
    )

    ax.set_ylabel(
        "Еталонна категорія"
    )

    ax.set_title(
        "Нормалізована матриця помилок"
        if normalized
        else "Матриця помилок"
    )

    maximum = (
        1.0 if normalized
        else matrix.max()
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            text = (
                f"{value * 100:.1f}%"
                if normalized
                else str(int(value))
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=10,
                color=(
                    "white"
                    if value > maximum / 2
                    else "black"
                )
            )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_class_metrics(
    report,
    output_path
):
    """Графік Precision, Recall та F1."""

    x = np.arange(len(LABELS))

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for i, metric in enumerate(
        ["precision", "recall", "f1-score"]
    ):

        values = [
            report[label][metric] * 100
            for label in LABELS
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=metric
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [EMOTION_LABELS[l] for l in LABELS],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Значення, %")
    ax.set_ylim(0, 100)

    ax.set_title(
        "Метрики якості за категоріями"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300
    )

    plt.close(fig)


def calculate_metrics(
    y_true,
    y_pred,
    output_dir
):
    """Розрахунок і збереження метрик."""

    if len(y_true) == 0:
        raise ValueError(
            "Немає результатів для оцінювання."
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {
        "samples": len(y_true),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred
            )
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0
            )
        )
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    normalized_matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
        normalize="true"
    )

    pd.DataFrame(report).T.to_csv(
        output_dir / "classification_report.csv",
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    pd.DataFrame(
        normalized_matrix,
        index=LABELS,
        columns=LABELS
    ).to_csv(
        output_dir / "confusion_matrix_normalized.csv"
    )

    save_confusion_matrix(
        matrix,
        LABELS,
        output_dir / "confusion_matrix.png"
    )

    save_confusion_matrix(
        normalized_matrix,
        LABELS,
        output_dir / "confusion_matrix_normalized.png",
        normalized=True
    )

    save_class_metrics(
        report,
        output_dir / "class_metrics.png"
    )

    with (
        output_dir / "metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    return summary