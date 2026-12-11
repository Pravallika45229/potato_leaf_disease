"""Dataset discovery, leakage-safe splitting, and TensorFlow input pipelines."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (256, 256)
CLASS_NAMES = ("Early Blight", "Healthy", "Late Blight")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RANDOM_SEED = 42


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int
    fingerprint: str


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[ImageRecord, ...]
    validation: tuple[ImageRecord, ...]
    test: tuple[ImageRecord, ...]
    class_names: tuple[str, ...] = CLASS_NAMES


def class_index_for_directory(name: str) -> int | None:
    normalized = re.sub(r"[^a-z]", "", name.casefold())
    if "early" in normalized and "blight" in normalized:
        return 0
    if "healthy" in normalized:
        return 1
    if "late" in normalized and "blight" in normalized:
        return 2
    return None


def find_dataset_directory(project_root: Path = PROJECT_ROOT) -> Path:
    """Find an existing PlantVillage folder without moving or modifying it."""
    candidates = (
        project_root / "PlantVillage",
        project_root / "training" / "PlantVillage",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    nested_candidates = sorted(
        path
        for path in project_root.glob("*/PlantVillage")
        if path.is_dir()
    )
    if nested_candidates:
        return nested_candidates[0]
    raise FileNotFoundError(
        "Could not find PlantVillage. Place the existing dataset at "
        f"'{project_root / 'PlantVillage'}' or '{project_root / 'training' / 'PlantVillage'}'."
    )


def get_class_directories(
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path, Path]:
    dataset_dir = find_dataset_directory(project_root)
    class_dirs: dict[int, Path] = {}
    for directory in dataset_dir.iterdir():
        if not directory.is_dir():
            continue
        class_index = class_index_for_directory(directory.name)
        if class_index is not None:
            if class_index in class_dirs:
                raise ValueError(
                    f"Multiple folders match '{CLASS_NAMES[class_index]}' in {dataset_dir}."
                )
            class_dirs[class_index] = directory

    missing = [CLASS_NAMES[index] for index in range(3) if index not in class_dirs]
    if missing:
        raise ValueError(
            f"Missing class folder(s) in {dataset_dir}: {', '.join(missing)}. "
            "Expected Early Blight, Healthy, and Late Blight."
        )
    return tuple(class_dirs[index] for index in range(3))


def get_dataset_counts(project_root: Path = PROJECT_ROOT) -> dict[str, int]:
    counts: dict[str, int] = {}
    for label, directory in enumerate(get_class_directories(project_root)):
        counts[CLASS_NAMES[label]] = sum(
            1
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
    return counts


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for block in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset_records(project_root: Path = PROJECT_ROOT) -> tuple[ImageRecord, ...]:
    records: list[ImageRecord] = []
    fingerprint_labels: dict[str, int] = {}
    for label, directory in enumerate(get_class_directories(project_root)):
        images = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
        for path in images:
            fingerprint = _fingerprint(path)
            previous_label = fingerprint_labels.setdefault(fingerprint, label)
            if previous_label != label:
                raise ValueError(
                    "Identical image content appears in different class folders: "
                    f"{path} and a file in '{CLASS_NAMES[previous_label]}'. "
                    "Resolve the conflicting labels before training."
                )
            records.append(ImageRecord(path, label, fingerprint))

    if not records:
        raise ValueError(
            f"No supported images were found in {find_dataset_directory(project_root)}."
        )
    counts = np.bincount([record.label for record in records], minlength=len(CLASS_NAMES))
    empty_classes = [CLASS_NAMES[index] for index, count in enumerate(counts) if count == 0]
    if empty_classes:
        raise ValueError(f"No images found for: {', '.join(empty_classes)}.")
    return tuple(records)


def split_dataset(
    records: tuple[ImageRecord, ...],
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    random_seed: int = RANDOM_SEED,
) -> DatasetSplit:
    """Create stratified 70/15/15 partitions, grouping identical image bytes."""
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Test and validation fractions must be between 0 and 1.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must sum to less than 1.")

    group_labels: dict[str, int] = {}
    for record in records:
        existing_label = group_labels.setdefault(record.fingerprint, record.label)
        if existing_label != record.label:
            raise ValueError("An identical image cannot have more than one class label.")

    unique_fingerprints = np.array(list(group_labels), dtype=object)
    group_targets = np.array(
        [group_labels[fingerprint] for fingerprint in unique_fingerprints],
        dtype=np.int64,
    )
    if np.min(np.bincount(group_targets, minlength=len(CLASS_NAMES))) < 3:
        raise ValueError(
            "Each class needs at least three unique images for train/validation/test splits."
        )

    train_validation_groups, test_groups = train_test_split(
        unique_fingerprints,
        test_size=test_fraction,
        random_state=random_seed,
        stratify=group_targets,
    )
    train_validation_targets = np.array(
        [group_labels[fingerprint] for fingerprint in train_validation_groups],
        dtype=np.int64,
    )
    validation_share = validation_fraction / (1.0 - test_fraction)
    train_groups, validation_groups = train_test_split(
        train_validation_groups,
        test_size=validation_share,
        random_state=random_seed,
        stratify=train_validation_targets,
    )

    train_fingerprints = set(train_groups.tolist())
    validation_fingerprints = set(validation_groups.tolist())
    test_fingerprints = set(test_groups.tolist())
    if (
        train_fingerprints & validation_fingerprints
        or train_fingerprints & test_fingerprints
        or validation_fingerprints & test_fingerprints
    ):
        raise RuntimeError("Dataset split contains duplicate-image leakage.")

    train = tuple(record for record in records if record.fingerprint in train_fingerprints)
    validation = tuple(
        record for record in records if record.fingerprint in validation_fingerprints
    )
    test = tuple(record for record in records if record.fingerprint in test_fingerprints)
    for split_name, split_records in (
        ("training", train),
        ("validation", validation),
        ("test", test),
    ):
        present_labels = {record.label for record in split_records}
        if len(present_labels) != len(CLASS_NAMES):
            raise ValueError(
                f"The {split_name} split is missing a class. Add more distinct "
                "images per class or review duplicate images in the dataset."
            )
    return DatasetSplit(train, validation, test)


def _decode_image(path, label):
    import tensorflow as tf

    contents = tf.io.read_file(path)
    return decode_image_contents(contents), label


def decode_image_contents(contents, crop_fraction: float = 1.0):
    """Decode, optionally center-crop, resize, and normalize image bytes."""
    import tensorflow as tf

    if not 0 < crop_fraction <= 1:
        raise ValueError("Crop fraction must be greater than 0 and at most 1.")
    image = tf.io.decode_image(contents, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    if crop_fraction < 1:
        image = tf.image.central_crop(image, central_fraction=crop_fraction)
    image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
    return tf.cast(image, tf.float32) / 255.0


def make_tf_dataset(
    records: tuple[ImageRecord, ...],
    batch_size: int,
    training: bool = False,
    class_weights: dict[int, float] | None = None,
):
    import tensorflow as tf

    if not records:
        raise ValueError("Cannot create a TensorFlow dataset from an empty split.")
    if class_weights is not None and not training:
        raise ValueError("Class weights may only be applied to the training split.")
    paths = [str(record.path) for record in records]
    labels = [record.label for record in records]
    if class_weights is None:
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        decode_function = _decode_image
    else:
        if any(
            label not in class_weights
            or not math.isfinite(class_weights[label])
            or class_weights[label] <= 0
            for label in set(labels)
        ):
            raise ValueError("Every training class needs a finite positive class weight.")
        sample_weights = [class_weights[label] for label in labels]
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels, sample_weights))

        def decode_weighted_image(path, label, sample_weight):
            image, label = _decode_image(path, label)
            return image, label, sample_weight

        decode_function = decode_weighted_image
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.map(
        decode_function,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not training,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
