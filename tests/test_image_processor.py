import cv2
import numpy as np
import pytest

from core.image_processor import (
    validate_file,
    decode_image,
    load_image,
    draw_face_boxes,
    save_image
)


def test_valid_file():

    validate_file("photo.jpg", 1024)


def test_invalid_extension():

    with pytest.raises(ValueError):
        validate_file("document.pdf", 1024)


def test_empty_file():

    with pytest.raises(ValueError):
        validate_file("photo.jpg", 0)


def test_large_file():

    with pytest.raises(ValueError):
        validate_file(
            "photo.jpg",
            21 * 1024 * 1024
        )


def test_decode_valid_image():

    original = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    original[:, :, 2] = 255

    success, encoded = cv2.imencode(
        ".png",
        original
    )

    assert success

    decoded = decode_image(
        encoded.tobytes(),
        "photo.png"
    )

    assert decoded.shape == (100, 100, 3)

    assert np.array_equal(
        original,
        decoded
    )


def test_corrupted_image():

    with pytest.raises(ValueError):
        decode_image(
            b"not an image",
            "photo.jpg"
        )


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_image(
            tmp_path / "missing.jpg"
        )


def test_save_and_load_image(tmp_path):

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    path = tmp_path / "result.png"

    save_image(image, path)

    assert path.is_file()

    loaded = load_image(path)

    assert np.array_equal(
        image,
        loaded
    )


def test_draw_face_boxes():

    image = np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )

    faces = [
        {
            "id": 1,
            "dominant_emotion": "happy",
            "score": 95.0,
            "region": {
                "x": 30,
                "y": 30,
                "w": 100,
                "h": 100
            }
        }
    ]

    result = draw_face_boxes(
        image,
        faces
    )

    assert result.shape == image.shape

    assert not np.array_equal(
        image,
        result
    )

    # Початкове зображення не змінене
    assert np.all(image == 0)


def test_selected_face_highlight():

    image = np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )

    faces = [
        {
            "id": 1,
            "dominant_emotion": "happy",
            "score": 90.0,

            "region": {
                "x": 40,
                "y": 40,
                "w": 100,
                "h": 100
            }
        }
    ]

    normal = draw_face_boxes(
        image,
        faces
    )

    highlighted = draw_face_boxes(
        image,
        faces,
        selected_id=1
    )

    assert normal.shape == highlighted.shape

    assert not np.array_equal(
        normal,
        highlighted
    )

    assert np.all(image == 0)
