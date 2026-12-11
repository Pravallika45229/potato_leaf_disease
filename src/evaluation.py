"""Evaluate models and save reports, curves, and side-by-side comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_test_set(model, test_data, class_names: tuple[str, ...]) -> dict:
    test_metrics = model.evaluate(test_data, verbose=0, return_dict=True)
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in test_data:
        probabilities = model.predict(images, verbose=0)
        true_labels.extend(np.asarray(labels).astype(int).tolist())
        predicted_labels.extend(np.argmax(probabilities, axis=1).astype(int).tolist())

    label_ids = list(range(len(class_names)))
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_ids,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=label_ids)
    return {
        "test_accuracy": float(test_metrics["accuracy"]),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "class_names": list(class_names),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_image_count": len(true_labels),
    }


def _artifact_path(output_dir: Path, file_prefix: str, file_name: str) -> Path:
    prefix = f"{file_prefix}_" if file_prefix else ""
    return output_dir / f"{prefix}{file_name}"


def _save_confusion_matrix(
    matrix: list[list[int]],
    class_names: tuple[str, ...],
    path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_ids = list(range(len(class_names)))
    values = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(values, cmap="Greens")
    axis.set(
        xticks=label_ids,
        yticks=label_ids,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = values.max() / 2 if values.size else 0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                str(values[row, column]),
                ha="center",
                va="center",
                color="white" if values[row, column] > threshold else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_and_save(
    model,
    train_data,
    validation_data,
    test_data,
    class_names: tuple[str, ...],
    history: dict,
    output_dir: Path,
    file_prefix: str = "",
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    training_metrics = model.evaluate(train_data, verbose=0, return_dict=True)
    validation_metrics = model.evaluate(validation_data, verbose=0, return_dict=True)
    test_results = evaluate_test_set(model, test_data, class_names)
    metrics = {
        "training_accuracy": float(training_metrics["accuracy"]),
        "validation_accuracy": float(validation_metrics["accuracy"]),
        **test_results,
    }

    with _artifact_path(output_dir, file_prefix, "evaluation.json").open(
        "w",
        encoding="utf-8",
    ) as result_file:
        json.dump(metrics, result_file, indent=2)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.get("accuracy", []), label="Training")
    axes[0].plot(history.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Accuracy by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(history.get("loss", []), label="Training")
    axes[1].plot(history.get("val_loss", []), label="Validation")
    axes[1].set_title("Loss by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        _artifact_path(output_dir, file_prefix, "training_curves.png"),
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

    _save_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        _artifact_path(output_dir, file_prefix, "confusion_matrix.png"),
        "Held-out test-set confusion matrix",
    )
    return metrics


def save_model_comparison(
    baseline_metrics: dict,
    candidate_metrics: dict,
    class_names: tuple[str, ...],
    output_dir: Path,
) -> dict:
    if baseline_metrics["test_image_count"] != candidate_metrics["test_image_count"]:
        raise ValueError("Baseline and candidate were not evaluated on the same test set.")
    if (
        baseline_metrics["class_names"] != list(class_names)
        or candidate_metrics["class_names"] != list(class_names)
    ):
        raise ValueError("Model class labels do not match the shared evaluation order.")

    comparison = {
        "test_image_count": baseline_metrics["test_image_count"],
        "class_names": list(class_names),
        "model_selection_metric": "validation macro F1",
        "baseline": baseline_metrics,
        "mobilenetv2": candidate_metrics,
        "delta_mobilenetv2_minus_baseline": {
            metric: float(candidate_metrics[metric] - baseline_metrics[metric])
            for metric in ("test_accuracy", "precision_macro", "recall_macro", "f1_macro")
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "model_comparison.json").open("w", encoding="utf-8") as result_file:
        json.dump(comparison, result_file, indent=2)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_ids = list(range(len(class_names)))
    baseline_matrix = np.asarray(baseline_metrics["confusion_matrix"])
    candidate_matrix = np.asarray(candidate_metrics["confusion_matrix"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, matrix, title in (
        (axes[0], baseline_matrix, "Baseline CNN"),
        (axes[1], candidate_matrix, "MobileNetV2"),
    ):
        image = axis.imshow(matrix, cmap="Greens")
        axis.set(
            xticks=label_ids,
            yticks=label_ids,
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted label",
            ylabel="True label",
            title=title,
        )
        plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else "black",
                )
    figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(
        output_dir / "model_comparison_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)
    return comparison


def save_robust_model_comparison(
    model_metrics: dict[str, dict],
    class_names: tuple[str, ...],
    output_dir: Path,
) -> dict:
    if not model_metrics:
        raise ValueError("At least one model is required for comparison.")
    reference = next(iter(model_metrics.values()))
    for model_name, metrics in model_metrics.items():
        if metrics["test_image_count"] != reference["test_image_count"]:
            raise ValueError(
                f"{model_name} was not evaluated on the same held-out test set."
            )
        if metrics["class_names"] != list(class_names):
            raise ValueError(f"{model_name} class labels do not match.")

    comparison = {
        "evaluation_context": (
            "PlantVillage held-out test split; this is in-distribution evaluation, "
            "not an independent real-world field evaluation."
        ),
        "test_image_count": reference["test_image_count"],
        "class_names": list(class_names),
        "model_selection_metric": "validation macro F1",
        "models": model_metrics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "robust_model_comparison.json").open(
        "w",
        encoding="utf-8",
    ) as result_file:
        json.dump(comparison, result_file, indent=2)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_ids = list(range(len(class_names)))
    figure, axes = plt.subplots(1, len(model_metrics), figsize=(6 * len(model_metrics), 5))
    if len(model_metrics) == 1:
        axes = [axes]
    for axis, (model_name, metrics) in zip(axes, model_metrics.items()):
        matrix = np.asarray(metrics["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Greens")
        axis.set(
            xticks=label_ids,
            yticks=label_ids,
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted label",
            ylabel="True label",
            title=model_name.replace("_", " ").title(),
        )
        plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else "black",
                )
    figure.colorbar(image, ax=axes, fraction=0.025, pad=0.04)
    figure.tight_layout()
    figure.savefig(
        output_dir / "robust_model_comparison_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)
    return comparison
