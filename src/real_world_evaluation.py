"""Evaluate saved models on an independent, labeled real-world image folder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.data_preprocessing import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    ImageRecord,
    class_index_for_directory,
    find_dataset_directory,
    make_tf_dataset,
)
from src.evaluation import _save_confusion_matrix, evaluate_test_set

MODEL_ARTIFACTS = {
    "baseline": (
        PROJECT_ROOT / "models" / "potato_leaf_cnn.keras",
        PROJECT_ROOT / "models" / "class_names.json",
    ),
    "mobilenetv2": (
        PROJECT_ROOT / "models" / "potato_leaf_mobilenetv2.keras",
        PROJECT_ROOT / "models" / "mobilenetv2_class_names.json",
    ),
    "robust": (
        PROJECT_ROOT / "models" / "potato_leaf_mobilenetv2_robust.keras",
        PROJECT_ROOT / "models" / "robust_class_names.json",
    ),
}


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for block in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plantvillage_fingerprints() -> set[str]:
    dataset_root = find_dataset_directory()
    return {
        _fingerprint(path)
        for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    }


def load_real_world_records(data_dir: Path) -> tuple[ImageRecord, ...]:
    data_dir = data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Real-world image directory does not exist: {data_dir}")
    plantvillage = find_dataset_directory().resolve()
    if (
        data_dir == plantvillage
        or plantvillage in data_dir.parents
        or data_dir in plantvillage.parents
    ):
        raise ValueError(
            "The real-world evaluation directory must be outside PlantVillage."
        )

    class_directories: dict[int, Path] = {}
    for directory in data_dir.iterdir():
        if not directory.is_dir():
            continue
        label = class_index_for_directory(directory.name)
        if label is not None:
            if label in class_directories:
                raise ValueError(
                    f"Multiple evaluation folders match '{CLASS_NAMES[label]}'."
                )
            class_directories[label] = directory
    missing = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES)) if i not in class_directories]
    if missing:
        raise ValueError(
            f"Missing labeled real-world class folder(s): {', '.join(missing)}."
        )

    plantvillage_hashes = _plantvillage_fingerprints()
    seen_hashes: set[str] = set()
    records: list[ImageRecord] = []
    for label, class_name in enumerate(CLASS_NAMES):
        images = sorted(
            path
            for path in class_directories[label].rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported photos found for '{class_name}'.")
        for path in images:
            fingerprint = _fingerprint(path)
            if fingerprint in plantvillage_hashes:
                raise ValueError(
                    f"Evaluation image duplicates a PlantVillage image: {path}"
                )
            if fingerprint in seen_hashes:
                raise ValueError(
                    f"Duplicate image content appears in the evaluation set: {path}"
                )
            seen_hashes.add(fingerprint)
            records.append(ImageRecord(path, label, fingerprint))
    return tuple(records)


def evaluate_real_world(
    data_dir: Path,
    model_names: list[str],
    output_dir: Path,
) -> dict:
    import tensorflow as tf

    records = load_real_world_records(data_dir)
    evaluation_data = make_tf_dataset(records, batch_size=32)
    image_counts = {
        class_name: sum(record.label == label for record in records)
        for label, class_name in enumerate(CLASS_NAMES)
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_results = {}
    for name in model_names:
        model_path, metadata_path = MODEL_ARTIFACTS[name]
        if not model_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Cannot evaluate '{name}': model or class metadata is missing. "
                f"Expected {model_path}."
            )
        with metadata_path.open(encoding="utf-8") as metadata_file:
            model_classes = json.load(metadata_file)
        if model_classes != list(CLASS_NAMES):
            raise ValueError(f"Class order in {metadata_path} does not match.")
        model = tf.keras.models.load_model(model_path)
        if model.output_shape[-1] != len(CLASS_NAMES):
            raise ValueError(f"Model output size does not match: {model_path}")
        metrics = evaluate_test_set(model, evaluation_data, CLASS_NAMES)
        metrics["evaluation_type"] = "independent real-world images"
        metrics["image_counts_by_class"] = image_counts
        metrics["dataset_directory"] = str(Path(data_dir).expanduser().resolve())
        model_results[name] = metrics
        _save_confusion_matrix(
            metrics["confusion_matrix"],
            CLASS_NAMES,
            output_dir / f"{name}_confusion_matrix.png",
            f"Independent real-world evaluation · {name}",
        )

    report = {
        "evaluation_type": "independent real-world images",
        "dataset_directory": str(Path(data_dir).expanduser().resolve()),
        "image_counts_by_class": image_counts,
        "class_names": list(CLASS_NAMES),
        "models": model_results,
    }
    with (output_dir / "real_world_comparison.json").open(
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(report, report_file, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate existing models on an independent labeled image folder. "
            "Images are never used for training."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder outside PlantVillage containing one subfolder per class.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_ARTIFACTS),
        default=["baseline", "mobilenetv2", "robust"],
        help="Saved model variants to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "real_world_evaluation",
        help="Directory for JSON reports and confusion matrices.",
    )
    args = parser.parse_args()
    results = evaluate_real_world(args.data_dir, args.models, args.output_dir)
    print(f"Evaluation images by class: {results['image_counts_by_class']}")
    for name, metrics in results["models"].items():
        print(
            f"{name}: accuracy={metrics['test_accuracy']:.4f}, "
            f"macro precision={metrics['precision_macro']:.4f}, "
            f"macro recall={metrics['recall_macro']:.4f}, "
            f"macro F1={metrics['f1_macro']:.4f}"
        )
    print(f"Independent evaluation saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
