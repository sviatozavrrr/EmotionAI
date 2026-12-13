from unittest.mock import patch

import numpy as np

from core.detector_comparison import (
    compare_detectors,
    create_summary_rows,
    create_detail_rows
)


def create_image():

    return np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )


def create_result():

    return {
        "face_count": 1,

        "processing_time": 1.25,

        "faces": [
            {
                "id": 1,

                "dominant_emotion": "happy",

                "dominant_emotion_ua": "Радість",

                "score": 90.0,

                "emotions": {
                    "happy": 90.0,
                    "neutral": 10.0
                },

                "region": {
                    "x": 20,
                    "y": 20,
                    "w": 50,
                    "h": 50
                }
            }
        ]
    }


def test_all_detectors():

    with patch(
        "core.detector_comparison."
        "EmotionAnalyzer.analyze",
        return_value=create_result()
    ) as mocked:

        comparison = compare_detectors(
            create_image()
        )

    assert mocked.call_count == 3

    assert len(comparison["results"]) == 3

    assert all(
        result["status"] == "success"
        for result in comparison["results"]
    )


def test_detector_failure():

    with patch(
        "core.detector_comparison."
        "EmotionAnalyzer.analyze",

        side_effect=[
            create_result(),
            RuntimeError("Test error"),
            create_result()
        ]
    ):

        comparison = compare_detectors(
            create_image()
        )

    assert len(comparison["results"]) == 3

    assert (
        comparison["results"][1]["status"]
        == "error"
    )

    assert (
        comparison["results"][2]["status"]
        == "success"
    )


def test_summary_rows():

    with patch(
        "core.detector_comparison."
        "EmotionAnalyzer.analyze",
        return_value=create_result()
    ):

        comparison = compare_detectors(
            create_image()
        )

    rows = create_summary_rows(comparison)

    assert len(rows) == 3

    assert rows[0]["Детектор"] == "OpenCV"

    assert rows[0]["Виявлено облич"] == 1


def test_detail_rows():

    with patch(
        "core.detector_comparison."
        "EmotionAnalyzer.analyze",
        return_value=create_result()
    ):

        comparison = compare_detectors(
            create_image()
        )

    rows = create_detail_rows(comparison)

    assert len(rows) == 3

    assert rows[0]["Радість"] == 90.0

    assert rows[0]["x"] == 20


def test_progress_callback():

    calls = []

    def callback(completed, total, name):

        calls.append(
            (completed, total, name)
        )

    with patch(
        "core.detector_comparison."
        "EmotionAnalyzer.analyze",
        return_value=create_result()
    ):

        compare_detectors(
            create_image(),
            progress_callback=callback
        )

    assert len(calls) == 6

    assert calls[-1] == (
        3,
        3,
        "RetinaFace"
    )