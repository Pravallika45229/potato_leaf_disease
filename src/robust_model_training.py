"""Train a new, augmentation-rich MobileNetV2 without replacing existing models."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from src.data_preprocessing import (
    CLASS_NAMES,
    PROJECT_ROOT,
    load_dataset_records,
    make_tf_dataset,
    split_dataset,
)
from src.evaluation import (
    evaluate_and_save,
    evaluate_test_set,
    save_robust_model_comparison,
)
from src.model_training import (
    BATCH_SIZE,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LAST_LAYERS,
    HEAD_EPOCHS,
    _class_weights_from_training_labels,
    _macro_f1,
    _training_callbacks,
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "potato_leaf_mobilenetv2_robust.keras"
CLASS_NAMES_PATH = MODEL_DIR / "robust_class_names.json"
BASELINE_MODEL_PATH = MODEL_DIR / "potato_leaf_cnn.keras"
BASELINE_CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
MOBILENET_MODEL_PATH = MODEL_DIR / "potato_leaf_mobilenetv2.keras"
MOBILENET_CLASS_NAMES_PATH = MODEL_DIR / "mobilenetv2_class_names.json"


def build_model():
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(256, 256, 3),
        include_top=False,
        weights="imagenet",
        name="mobilenetv2_backbone",
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(256, 256, 3), name="leaf_image")
    x = tf.keras.layers.RandomFlip(
        "horizontal_and_vertical",
        name="random_flip",
    )(inputs)
    x = tf.keras.layers.RandomRotation(0.04, name="random_rotation")(x)
    x = tf.keras.layers.RandomZoom(0.08, name="random_zoom")(x)
    x = tf.keras.layers.RandomTranslation(
        height_factor=0.05,
        width_factor=0.05,
        fill_mode="reflect",
        name="random_translation",
    )(x)
    x = tf.keras.layers.RandomBrightness(
        factor=0.15,
        value_range=(0.0, 1.0),
        name="random_brightness",
    )(x)
    x = tf.keras.layers.RandomContrast(0.15, name="random_contrast")(x)
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_input_range",
    )(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dropout(0.35, name="head_dropout")(x)
    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="class_features",
    )(x)
    x = tf.keras.layers.Dropout(0.25, name="class_dropout")(x)
    outputs = tf.keras.layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
        name="class_probabilities",
    )(x)
    model = tf.keras.Model(inputs, outputs, name="potato_leaf_mobilenetv2_robust")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _validate_model_artifacts(model_path: Path, class_names_path: Path) -> None:
    if not model_path.is_file() or not class_names_path.is_file():
        raise FileNotFoundError(
            f"Required comparison model or class metadata is missing: {model_path}."
        )
    with class_names_path.open(encoding="utf-8") as metadata_file:
        saved_classes = json.load(metadata_file)
    if tuple(saved_classes) != CLASS_NAMES:
        raise ValueError(f"Class order in {class_names_path} does not match the dataset.")


def train_model() -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _validate_model_artifacts(BASELINE_MODEL_PATH, BASELINE_CLASS_NAMES_PATH)
    _validate_model_artifacts(MOBILENET_MODEL_PATH, MOBILENET_CLASS_NAMES_PATH)

    records = load_dataset_records()
    split = split_dataset(records)
    print(f"Dataset images: {len(records)}")
    print(
        f"Training: {len(split.train)} | Validation: {len(split.validation)} "
        f"| Test: {len(split.test)}"
    )
    for label, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_name}: "
            f"{sum(record.label == label for record in records)}"
        )

    class_weights = _class_weights_from_training_labels(
        [record.label for record in split.train]
    )
    print(f"Training-only class weights: {class_weights}")
    training_data = make_tf_dataset(
        split.train,
        BATCH_SIZE,
        training=True,
        class_weights=class_weights,
    )
    train_evaluation_data = make_tf_dataset(split.train, BATCH_SIZE)
    validation_data = make_tf_dataset(split.validation, BATCH_SIZE)
    test_data = make_tf_dataset(split.test, BATCH_SIZE)
    model = build_model()
    model.summary()

    with tempfile.TemporaryDirectory(
        prefix="robust-mobilenetv2-training-",
        dir=MODEL_DIR,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        head_checkpoint = temporary_path / "head_best.keras"
        fine_tuned_checkpoint = temporary_path / "fine_tuned_best.keras"
        head_history = model.fit(
            training_data,
            validation_data=validation_data,
            epochs=HEAD_EPOCHS,
            callbacks=_training_callbacks(validation_data, head_checkpoint),
            shuffle=False,
            verbose=1,
        )
        head_model = tf.keras.models.load_model(head_checkpoint)
        head_score = _macro_f1(head_model, validation_data)
        frozen_head_model = tf.keras.models.load_model(head_checkpoint)
        backbone = head_model.get_layer("mobilenetv2_backbone")
        backbone.trainable = True
        fine_tune_start = max(0, len(backbone.layers) - FINE_TUNE_LAST_LAYERS)
        for index, layer in enumerate(backbone.layers):
            layer.trainable = (
                index >= fine_tune_start
                and not isinstance(layer, tf.keras.layers.BatchNormalization)
            )
        head_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = head_model.fit(
            training_data,
            validation_data=validation_data,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=_training_callbacks(validation_data, fine_tuned_checkpoint),
            shuffle=False,
            verbose=1,
        )
        fine_tuned_model = tf.keras.models.load_model(fine_tuned_checkpoint)
        fine_tuned_score = _macro_f1(fine_tuned_model, validation_data)
        selected_model = (
            fine_tuned_model
            if fine_tuned_score > head_score
            else frozen_head_model
        )
        selected_model.save(MODEL_PATH)

    history = {}
    for key in set(head_history.history) | set(fine_tune_history.history):
        history[key] = head_history.history.get(key, []) + fine_tune_history.history.get(
            key, []
        )
    with CLASS_NAMES_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(list(CLASS_NAMES), metadata_file, indent=2)

    baseline_model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    existing_mobilenet = tf.keras.models.load_model(MOBILENET_MODEL_PATH)
    robust_model = tf.keras.models.load_model(MODEL_PATH)
    model_metrics = {
        "baseline_cnn": evaluate_test_set(baseline_model, test_data, CLASS_NAMES),
        "mobilenetv2_original": evaluate_test_set(
            existing_mobilenet,
            test_data,
            CLASS_NAMES,
        ),
        "mobilenetv2_robust": evaluate_and_save(
            model=robust_model,
            train_data=train_evaluation_data,
            validation_data=validation_data,
            test_data=test_data,
            class_names=CLASS_NAMES,
            history=history,
            output_dir=MODEL_DIR,
            file_prefix="robust_mobilenetv2",
        ),
    }
    save_robust_model_comparison(model_metrics, CLASS_NAMES, MODEL_DIR)
    for model_name, metrics in model_metrics.items():
        print(
            f"{model_name} PlantVillage test accuracy: "
            f"{metrics['test_accuracy']:.4f}; macro F1: {metrics['f1_macro']:.4f}"
        )
    print(f"Robust model saved to: {MODEL_PATH}")
    print(
        "Comparison is on the existing PlantVillage split only; "
        "it does not measure real-world generalization."
    )
    return model_metrics["mobilenetv2_robust"]


if __name__ == "__main__":
    train_model()
