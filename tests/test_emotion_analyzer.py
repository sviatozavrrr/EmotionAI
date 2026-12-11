from unittest.mock import patch

import numpy as np
import pytest

from core.emotion_analyzer import EmotionAnalyzer


def create_test_image():

    return np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )


def create_mock_face(x=10):

    return {
        "dominant_emotion": "happy",

        "emotion": {
            "happy": 90.0,
            "neutral": 10.0,
            "angry": 0.0,
            "sad": 0.0,
            "fear": 0.0,
            "surprise": 0.0,
            "disgust": 0.0
        },

        "region": {
            "x": x,
            "y": 10,
            "w": 50,
            "h": 50
        }
    }


def test_invalid_image():

    analyzer = EmotionAnalyzer()

    with pytest.raises(ValueError):
        analyzer.analyze(None)


def test_single_face():

    analyzer = EmotionAnalyzer()

    mock_result = [create_mock_face()]

    with patch(
        "core.emotion_analyzer.DeepFace.analyze",
        return_value=mock_result
    ):

        result = analyzer.analyze(
            create_test_image()
        )

    assert result["face_count"] == 1

    face = result["faces"][0]

    assert face["dominant_emotion"] == "happy"

    assert face["dominant_emotion_ua"] == "Радість"

    assert face["score"] == 90.0

    assert len(face["emotions"]) == 7

    assert result["processing_time"] >= 0


def test_multiple_faces():

    analyzer = EmotionAnalyzer()

    mock_result = [
        create_mock_face(x=100),
        create_mock_face(x=10)
    ]

    with patch(
        "core.emotion_analyzer.DeepFace.analyze",
        return_value=mock_result
    ):

        result = analyzer.analyze(
            create_test_image()
        )

    assert result["face_count"] == 2

    assert result["faces"][0]["id"] == 1

    assert result["faces"][1]["id"] == 2

    assert result["faces"][0]["region"]["x"] == 10

    assert result["faces"][1]["region"]["x"] == 100


def test_no_face():

    analyzer = EmotionAnalyzer()

    with patch(
        "core.emotion_analyzer.DeepFace.analyze",
        side_effect=ValueError(
            "Face could not be detected"
        )
    ):

        result = analyzer.analyze(
            create_test_image()
        )

    assert result["face_count"] == 0

    assert result["faces"] == []


def test_unexpected_error():

    analyzer = EmotionAnalyzer()

    with patch(
        "core.emotion_analyzer.DeepFace.analyze",
        side_effect=ValueError(
            "Unexpected model error"
        )
    ):

        with pytest.raises(ValueError):

            analyzer.analyze(
                create_test_image()
            )