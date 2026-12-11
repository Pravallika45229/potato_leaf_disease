"""Train, fine-tune, and compare the potato leaf MobileNetV2 model."""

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
    save_model_comparison,
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "potato_leaf_mobilenetv2.keras"
CLASS_NAMES_PATH = MODEL_DIR / "mobilenetv2_class_names.json"
BASELINE_MODEL_PATH = MODEL_DIR / "potato_leaf_cnn.keras"
BASELINE_CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
BATCH_SIZE = 32
HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LAST_LAYERS = 30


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
    x = tf.keras.layers.RandomFlip("horizontal", name="random_flip")(inputs)
    x = tf.keras.layers.RandomRotation(0.06, name="random_rotation")(x)
    x = tf.keras.layers.RandomZoom(0.08, name="random_zoom")(x)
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
    model = tf.keras.Model(inputs, outputs, name="potato_leaf_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _macro_f1(model, dataset) -> float:
    from sklearn.metrics import f1_score

    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in dataset:
        probabilities = model(images, training=False).numpy()
        true_labels.extend(np.asarray(labels).astype(int).tolist())
        predicted_labels.extend(np.argmax(probabilities, axis=1).astype(int).tolist())
    return float(
        f1_score(
            true_labels,
            predicted_labels,
            labels=list(range(len(CLASS_NAMES))),
            average="macro",
            zero_division=0,
        )
    )


def _validation_macro_f1_callback(validation_data):
    import tensorflow as tf

    class ValidationMacroF1(tf.keras.callbacks.Callback):
        def on_epoch_end(self, _epoch, logs=None):
            if logs is None:
                raise RuntimeError("Keras did not provide epoch metrics.")
            logs["val_macro_f1"] = _macro_f1(self.model, validation_data)

    return ValidationMacroF1()


def _training_callbacks(validation_data, checkpoint_path: Path):
    import tensorflow as tf

    return [
        _validation_macro_f1_callback(validation_data),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def _class_weights_from_training_labels(labels: list[int]) -> dict[int, float]:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        raise ValueError("The training split must contain every disease class.")
    total = len(labels)
    return {
        class_index: float(total / (len(CLASS_NAMES) * counts[class_index]))
        for class_index in range(len(CLASS_NAMES))
    }


def _check_baseline() -> None:
    if not BASELINE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Baseline CNN not found at {BASELINE_MODEL_PATH}; it must be preserved "
            "to compare both models on the same held-out test split."
        )
    if not BASELINE_CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(
            f"Baseline class metadata not found at {BASELINE_CLASS_NAMES_PATH}."
        )
    with BASELINE_CLASS_NAMES_PATH.open(encoding="utf-8") as metadata_file:
        baseline_classes = json.load(metadata_file)
    if tuple(baseline_classes) != CLASS_NAMES:
        raise ValueError(
            "Baseline class indices do not match the current dataset order. "
            "Refusing to compare incompatible model outputs."
        )


def train_model() -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _check_baseline()

    records = load_dataset_records()
    split = split_dataset(records)
    print(f"Dataset images: {len(records)}")
    print(
        f"Training: {len(split.train)} | Validation: {len(split.validation)} "
        f"| Test: {len(split.test)}"
    )
    for label, class_name in enumerate(CLASS_NAMES):
        count = sum(record.label == label for record in records)
        print(f"  {class_name}: {count}")

    training_labels = [record.label for record in split.train]
    class_weights = _class_weights_from_training_labels(training_labels)
    print(f"Training-only class weights: {class_weights}")

    weighted_train_data = make_tf_dataset(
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
        prefix="mobilenetv2-training-",
        dir=MODEL_DIR,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        head_checkpoint = temporary_path / "head_best.keras"
        fine_tuned_checkpoint = temporary_path / "fine_tuned_best.keras"

        head_history = model.fit(
            weighted_train_data,
            validation_data=validation_data,
            epochs=HEAD_EPOCHS,
            callbacks=_training_callbacks(validation_data, head_checkpoint),
            shuffle=False,
            verbose=1,
        )
        head_model = tf.keras.models.load_model(head_checkpoint)
        head_score = _macro_f1(head_model, validation_data)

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
            weighted_train_data,
            validation_data=validation_data,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=_training_callbacks(validation_data, fine_tuned_checkpoint),
            shuffle=False,
            verbose=1,
        )

        fine_tuned_model = tf.keras.models.load_model(fine_tuned_checkpoint)
        fine_tuned_score = _macro_f1(fine_tuned_model, validation_data)
        if fine_tuned_score > head_score:
            selected_model = fine_tuned_model
            selected_stage = "fine-tuned"
        else:
            selected_model = head_model
            selected_stage = "frozen-backbone head"
        selected_model.save(MODEL_PATH)

    combined_history = {}
    for key in set(head_history.history) | set(fine_tune_history.history):
        combined_history[key] = (
            head_history.history.get(key, [])
            + fine_tune_history.history.get(key, [])
        )
    with CLASS_NAMES_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(list(CLASS_NAMES), metadata_file, indent=2)

    baseline_model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    if baseline_model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "Baseline model output size does not match the three dataset classes."
        )
    baseline_metrics = evaluate_test_set(
        baseline_model,
        test_data,
        CLASS_NAMES,
    )
    candidate_model = tf.keras.models.load_model(MODEL_PATH)
    results = evaluate_and_save(
        model=candidate_model,
        train_data=train_evaluation_data,
        validation_data=validation_data,
        test_data=test_data,
        class_names=CLASS_NAMES,
        history=combined_history,
        output_dir=MODEL_DIR,
        file_prefix="mobilenetv2",
    )
    save_model_comparison(
        baseline_metrics=baseline_metrics,
        candidate_metrics=results,
        class_names=CLASS_NAMES,
        output_dir=MODEL_DIR,
    )
    print(f"Selected stage: {selected_stage}")
    print(f"Baseline test accuracy: {baseline_metrics['test_accuracy']:.4f}")
    print(f"MobileNetV2 test accuracy: {results['test_accuracy']:.4f}")
    print(f"Baseline macro F1: {baseline_metrics['f1_macro']:.4f}")
    print(f"MobileNetV2 macro F1: {results['f1_macro']:.4f}")
    print(f"Improved model saved to: {MODEL_PATH}")
    print(f"Comparison saved to: {MODEL_DIR / 'model_comparison.json'}")
    return results


if __name__ == "__main__":
    train_model()
