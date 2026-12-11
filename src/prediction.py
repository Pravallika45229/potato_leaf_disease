"""Load the trained CNN and classify uploaded leaf images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data_preprocessing import PROJECT_ROOT, decode_image_contents

MODEL_DIR = PROJECT_ROOT / "models"
ROBUST_MODEL_PATH = MODEL_DIR / "potato_leaf_mobilenetv2_robust.keras"
ROBUST_CLASS_NAMES_PATH = MODEL_DIR / "robust_class_names.json"
MODEL_PATH = MODEL_DIR / "potato_leaf_mobilenetv2.keras"
CLASS_NAMES_PATH = MODEL_DIR / "mobilenetv2_class_names.json"
BASELINE_MODEL_PATH = MODEL_DIR / "potato_leaf_cnn.keras"
BASELINE_CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


class InvalidImageError(ValueError):
    """Raised when an upload is not a readable image."""


def active_model_paths(use_robust: bool = False) -> tuple[Path, Path]:
    if use_robust and ROBUST_MODEL_PATH.is_file():
        return ROBUST_MODEL_PATH, ROBUST_CLASS_NAMES_PATH
    if MODEL_PATH.is_file():
        return MODEL_PATH, CLASS_NAMES_PATH
    if ROBUST_MODEL_PATH.is_file():
        return ROBUST_MODEL_PATH, ROBUST_CLASS_NAMES_PATH
    return BASELINE_MODEL_PATH, BASELINE_CLASS_NAMES_PATH


def load_model(model_path: Path | None = None):
    import tensorflow as tf

    if model_path is None:
        model_path, _ = active_model_paths()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run "
            "'python -m src.model_training' before making predictions."
        )
    return tf.keras.models.load_model(model_path)


def load_class_names(metadata_path: Path | None = None) -> tuple[str, ...]:
    if metadata_path is None:
        _, metadata_path = active_model_paths()
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Model class metadata not found at {metadata_path}. "
            "Train the model to create it."
        )
    with metadata_path.open(encoding="utf-8") as metadata_file:
        class_names = json.load(metadata_file)
    if not isinstance(class_names, list) or not all(
        isinstance(name, str) for name in class_names
    ):
        raise ValueError(f"Invalid class metadata in {metadata_path}.")
    return tuple(class_names)


def preprocess_image(
    image_file,
    center_crop: bool = False,
    crop_fraction: float = 0.8,
) -> np.ndarray:
    import tensorflow as tf

    try:
        image_bytes = image_file.read()
        if not image_bytes:
            raise ValueError("The uploaded image is empty.")
        if not center_crop:
            crop_fraction = 1.0
        image = decode_image_contents(
            tf.convert_to_tensor(image_bytes),
            crop_fraction=crop_fraction,
        )
        pixels = image.numpy()
    except (tf.errors.InvalidArgumentError, OSError, TypeError, ValueError) as error:
        raise InvalidImageError(
            "The uploaded file is not a supported or readable image. "
            "Please choose a valid JPG, PNG, or WEBP image."
        ) from error
    return np.expand_dims(pixels, axis=0)


def predict_image(
    image_file,
    model,
    class_names: tuple[str, ...],
    center_crop: bool = False,
    crop_fraction: float = 0.8,
) -> dict[str, float | str]:
    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "The saved model output does not match the saved class metadata. "
            "Retrain the model to refresh both files."
        )
    batch = preprocess_image(
        image_file,
        center_crop=center_crop,
        crop_fraction=crop_fraction,
    )
    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    predicted_index = int(np.argmax(probabilities))
    return {
        "class_name": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
    }
