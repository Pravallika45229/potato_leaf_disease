"""Streamlit interface for Potato Health AI."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from src.data_preprocessing import CLASS_NAMES, PROJECT_ROOT, get_dataset_counts
from src.prediction import (
    InvalidImageError,
    active_model_paths,
    load_class_names,
    load_model,
    preprocess_image,
    predict_image,
)

MODEL_DIR = PROJECT_ROOT / "models"
BASELINE_EVALUATION_PATH = MODEL_DIR / "evaluation.json"
MOBILENET_EVALUATION_PATH = MODEL_DIR / "mobilenetv2_evaluation.json"
ROBUST_EVALUATION_PATH = MODEL_DIR / "robust_mobilenetv2_evaluation.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.json"
ROBUST_COMPARISON_PATH = MODEL_DIR / "robust_model_comparison.json"
REAL_WORLD_EVALUATION_PATH = (
    MODEL_DIR / "real_world_evaluation" / "real_world_comparison.json"
)

DISEASE_INFO = {
    "Early Blight": {
        "icon": "🍂",
        "summary": "A fungal disease commonly associated with Alternaria species.",
        "details": "Symptoms often include brown leaf spots with concentric rings and "
        "yellowing around affected areas. This visual model is an educational aid, "
        "not a substitute for expert diagnosis.",
    },
    "Healthy": {
        "icon": "🌿",
        "summary": "The model found visual patterns most similar to healthy leaves.",
        "details": "Continue regular crop monitoring. Lighting, image quality, and "
        "field conditions can affect predictions.",
    },
    "Late Blight": {
        "icon": "💧",
        "summary": "A destructive disease commonly associated with Phytophthora infestans.",
        "details": "It can cause dark, water-soaked lesions and may progress quickly "
        "under favorable conditions. Seek local agricultural advice if symptoms are "
        "suspected.",
    },
}


st.set_page_config(
    page_title="Potato Health AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --forest: #143b2b; --leaf: #2c8058; --mint: #eaf5ee; --ink: #193329; }
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
    .stApp { background: linear-gradient(160deg, #f8fbf8 0%, #f1f7f2 100%); color: var(--ink); }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; color: var(--forest); }
    [data-testid="stSidebar"] { background: #143b2b; }
    [data-testid="stSidebar"] * { color: #f3fbf5 !important; }
    .hero { padding: 2.4rem 2.6rem; border-radius: 24px; color: white;
      background: linear-gradient(120deg, #143b2b 0%, #236343 58%, #45966b 100%);
      box-shadow: 0 16px 40px rgba(20,59,43,.13); margin-bottom: 1.3rem; }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.3rem); margin: .25rem 0 .7rem; }
    .hero p { color: #e3f2e8; font-size: 1.06rem; max-width: 760px; }
    .eyebrow { text-transform: uppercase; letter-spacing: .16em; font-weight: 700;
      font-size: .75rem; color: #a7d8b8; }
    .panel { background: white; padding: 1.35rem 1.5rem; border-radius: 18px;
      border: 1px solid #e5eee7; box-shadow: 0 8px 26px rgba(25,65,43,.045); height: 100%; }
    .panel h3 { margin-top: .15rem; }
    .metric { font: 800 2rem 'Segoe UI', sans-serif; color: var(--forest); }
    .muted { color: #698074; }
    .stButton > button { border-radius: 10px; background: #26734e; border: 0;
      color: white; font-weight: 700; padding: .65rem 1.2rem; }
    .stButton > button:hover { background: #174e34; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def dataset_counts() -> dict[str, int]:
    return get_dataset_counts()


def evaluation_results() -> dict | None:
    path = next(
        (
            candidate
            for candidate in (
                MOBILENET_EVALUATION_PATH,
                ROBUST_EVALUATION_PATH,
                BASELINE_EVALUATION_PATH,
            )
            if candidate.is_file()
        ),
        None,
    )
    if path is None:
        return None
    try:
        with path.open(encoding="utf-8") as result_file:
            return json.load(result_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read model evaluation results from {path}: {error}") from error


def comparison_results() -> dict | None:
    path = ROBUST_COMPARISON_PATH if ROBUST_COMPARISON_PATH.is_file() else COMPARISON_PATH
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as result_file:
            return json.load(result_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read model comparison results from {path}: {error}") from error


def real_world_results() -> dict | None:
    if not REAL_WORLD_EVALUATION_PATH.is_file():
        return None
    try:
        with REAL_WORLD_EVALUATION_PATH.open(encoding="utf-8") as result_file:
            return json.load(result_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read independent evaluation results from "
            f"{REAL_WORLD_EVALUATION_PATH}: {error}"
        ) from error


@st.cache_resource(show_spinner="Loading the trained model...")
def cached_model(model_path: str, model_mtime_ns: int):
    path = Path(model_path)
    if path.stat().st_mtime_ns != model_mtime_ns:
        raise RuntimeError("The model changed while loading; please retry the prediction.")
    return load_model(path)


def section_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
        f'<p class="muted">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def metric_card(title: str, value: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="panel"><div class="muted">{title}</div>'
        f'<div class="metric">{value}</div><div class="muted">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def home_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">POTATO HEALTH AI · COMPUTER VISION</div>
          <h1>A clearer view of crop health.</h1>
          <p>Explore an image-based screening tool that classifies potato leaves as
          Early Blight, Healthy, or Late Blight using a MobileNetV2 model fine-tuned
          on the project's PlantVillage images.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("From leaf photo to prediction")
    step_columns = st.columns(3)
    steps = [
        ("01 · UPLOAD", "Choose a clear leaf photo", "Use a JPG, PNG, or WEBP image."),
        ("02 · ANALYZE", "Let the CNN inspect patterns", "The model resizes and normalizes the image."),
        ("03 · REVIEW", "Read the predicted class", "See the model's score and class guidance."),
    ]
    for column, (label, title, description) in zip(step_columns, steps):
        with column:
            st.markdown(
                f'<div class="panel"><div class="eyebrow">{label}</div>'
                f'<h3>{title}</h3><p class="muted">{description}</p></div>',
                unsafe_allow_html=True,
            )

    st.subheader("Three categories")
    class_columns = st.columns(3)
    for column, name in zip(class_columns, CLASS_NAMES):
        info = DISEASE_INFO[name]
        with column:
            st.markdown(
                f'<div class="panel"><h3>{info["icon"]} {name}</h3>'
                f'<p class="muted">{info["summary"]}</p></div>',
                unsafe_allow_html=True,
            )
    st.info(
        "This application is an educational screening aid. Predictions and confidence "
        "scores are not guaranteed diagnostic accuracy or agricultural advice."
    )


def detection_page() -> None:
    section_header(
        "IMAGE SCREENING",
        "Disease detection",
        "Upload a potato leaf image and run the locally trained model.",
    )
    uploaded_file = st.file_uploader(
        "Choose a potato leaf image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="For useful results, use a well-lit, focused image of one leaf.",
    )
    if uploaded_file is None:
        st.markdown(
            '<div class="panel"><h3>Ready when you are</h3><p class="muted">'
            "Add a clear image to see the uploaded photo and request a prediction."
            "</p></div>",
            unsafe_allow_html=True,
        )
        return

    use_robust = False
    if (MODEL_DIR / "potato_leaf_mobilenetv2_robust.keras").is_file():
        use_robust = st.checkbox(
            "Try experimental augmented model (not field-validated)",
            help=(
                "The original MobileNetV2 remains the default. Compare this candidate "
                "with independently labeled field photos before relying on it."
            ),
        )

    image_bytes = uploaded_file.getvalue()
    use_center_crop = st.checkbox(
        "Focus on a centered leaf with a center crop",
        help=(
            "Use only when the leaf is centered and crop margins are mostly background. "
            "This is a simple crop, not automatic leaf segmentation."
        ),
    )
    crop_fraction = 0.8
    if use_center_crop:
        crop_fraction = st.slider(
            "Image area to keep",
            min_value=0.55,
            max_value=0.95,
            value=0.80,
            step=0.05,
            help="The retained area is centered before resizing to the model input size.",
        )
    try:
        preview = preprocess_image(
            BytesIO(image_bytes),
            center_crop=use_center_crop,
            crop_fraction=crop_fraction,
        )[0]
    except InvalidImageError as error:
        st.error(str(error))
        return
    st.image(
        preview,
        caption=(
            "Model input preview after center crop and resize"
            if use_center_crop
            else "Model input preview after resize"
        ),
        width="stretch",
    )
    if st.button("Analyze leaf", type="primary"):
        model_path, metadata_path = active_model_paths(use_robust=use_robust)
        if not model_path.is_file():
            st.warning(
                "The model has not been trained yet. From the project folder, run "
                "`python -m src.model_training`, then refresh this page."
            )
            return
        try:
            model_stat = model_path.stat()
            model = cached_model(str(model_path), model_stat.st_mtime_ns)
            class_names = load_class_names(metadata_path)
            prediction = predict_image(
                BytesIO(image_bytes),
                model,
                class_names,
                center_crop=use_center_crop,
                crop_fraction=crop_fraction,
            )
        except InvalidImageError as error:
            st.error(str(error))
            return
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            st.error(f"Could not make a prediction: {error}")
            return

        disease = str(prediction["class_name"])
        confidence = float(prediction["confidence"])
        info = DISEASE_INFO.get(disease)
        if info is None:
            st.error(f"The trained model returned an unsupported class: {disease}.")
            return
        st.markdown("---")
        result_columns = st.columns([1.3, 1])
        with result_columns[0]:
            st.success(f"{info['icon']} Prediction: **{disease}**")
            st.progress(confidence, text=f"Model score: {confidence:.1%}")
        with result_columns[1]:
            st.markdown(
                f'<div class="panel"><h3>{info["summary"]}</h3>'
                f'<p class="muted">{info["details"]}</p></div>',
                unsafe_allow_html=True,
            )
        st.caption(
            "The score reflects the model's output for this image; it is not a "
            "probability of diagnostic correctness."
        )


def dataset_page() -> None:
    section_header(
        "TRAINING DATA",
        "Dataset information",
        "Image counts are read from the existing local PlantVillage class folders.",
    )
    try:
        counts = dataset_counts()
    except (FileNotFoundError, ValueError, OSError) as error:
        st.error(f"Dataset information is unavailable: {error}")
        return

    total = sum(counts.values())
    total_col, class_cols = st.columns([1, 3])
    with total_col:
        metric_card("Total images", f"{total:,}", "Across the three classes")
    for column, name in zip(class_cols.columns(3), CLASS_NAMES):
        with column:
            metric_card(name, f"{counts[name]:,}", "Local images")
    figure, axis = plt.subplots(figsize=(8, 3.8))
    bars = axis.bar(
        list(counts),
        list(counts.values()),
        color=["#43956a", "#8ac69c", "#286a49"],
        width=0.58,
    )
    axis.set_ylabel("Images")
    axis.set_title("Class distribution")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.bar_label(bars, padding=4)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def performance_page() -> None:
    section_header(
        "MODEL VALIDATION",
        "Model performance",
        "Metrics below are loaded from the evaluation of the saved model on held-out data.",
    )
    try:
        results = evaluation_results()
        comparison = comparison_results()
        real_world = real_world_results()
    except RuntimeError as error:
        st.error(str(error))
        return
    if results is None:
        st.info(
            "No evaluation results are available yet. Train the model with "
            "`python -m src.model_training` to generate metrics and plots."
        )
        return

    if comparison is not None:
        st.subheader("Same-test-set comparison")
        if "models" in comparison:
            model_metrics = comparison["models"]
            comparison_columns = st.columns(len(model_metrics))
            for column, (model_name, metrics) in zip(
                comparison_columns,
                model_metrics.items(),
            ):
                with column:
                    metric_card(
                        model_name.replace("_", " ").title(),
                        f"{metrics['test_accuracy']:.1%}",
                        f"Macro F1: {metrics['f1_macro']:.1%}",
                    )
            st.caption(comparison.get("evaluation_context", ""))
        else:
            comparison_columns = st.columns(3)
            baseline = comparison["baseline"]
            mobilenet = comparison["mobilenetv2"]
            delta = comparison["delta_mobilenetv2_minus_baseline"]
            for column, title, value in (
                (
                    comparison_columns[0],
                    "Baseline CNN · test accuracy",
                    baseline["test_accuracy"],
                ),
                (
                    comparison_columns[1],
                    "MobileNetV2 · test accuracy",
                    mobilenet["test_accuracy"],
                ),
                (
                    comparison_columns[2],
                    "Macro F1 change",
                    delta["f1_macro"],
                ),
            ):
                with column:
                    formatted = (
                        f"{value:+.1%}"
                        if title == "Macro F1 change"
                        else f"{value:.1%}"
                    )
                    metric_card(title, formatted, "Held-out test set")

    metric_columns = st.columns(5)
    metrics = [
        ("Training accuracy", "training_accuracy"),
        ("Validation accuracy", "validation_accuracy"),
        ("Test accuracy", "test_accuracy"),
        ("Macro precision", "precision_macro"),
        ("Macro F1-score", "f1_macro"),
    ]
    for column, (label, key) in zip(metric_columns, metrics):
        value = results.get(key)
        with column:
            metric_card(label, f"{value:.1%}" if isinstance(value, (int, float)) else "—")
    if isinstance(results.get("recall_macro"), (int, float)):
        st.caption(f"Macro recall: {results['recall_macro']:.1%}")

    prefix = (
        "robust_mobilenetv2_"
        if ROBUST_EVALUATION_PATH.is_file()
        else "mobilenetv2_"
        if MOBILENET_EVALUATION_PATH.is_file()
        else ""
    )
    curves_path = MODEL_DIR / f"{prefix}training_curves.png"
    confusion_path = MODEL_DIR / f"{prefix}confusion_matrix.png"
    image_columns = st.columns(2)
    for column, image_path, caption in (
        (image_columns[0], curves_path, "Training and validation curves"),
        (image_columns[1], confusion_path, "Test-set confusion matrix"),
    ):
        with column:
            if image_path.is_file():
                st.image(str(image_path), caption=caption, width="stretch")
    report = results.get("classification_report")
    if isinstance(report, dict):
        with st.expander("View classification report"):
            st.json(report)

    st.subheader("Independent real-world evaluation")
    if real_world is None:
        st.info(
            "PlantVillage test results do not establish performance on phone photos. "
            "No independent field-photo evaluation is available until you provide a "
            "separate labeled image folder and run `python -m src.real_world_evaluation`."
        )
    else:
        st.caption(
            "Results below use only the separately labeled images supplied to the "
            "real-world evaluation procedure; they are not a guarantee of future performance."
        )
        st.write("Images per class:", real_world["image_counts_by_class"])
        world_models = real_world["models"]
        world_columns = st.columns(len(world_models))
        for column, (model_name, metrics) in zip(world_columns, world_models.items()):
            with column:
                metric_card(
                    model_name.replace("_", " ").title(),
                    f"{metrics['test_accuracy']:.1%}",
                    f"Macro F1: {metrics['f1_macro']:.1%}",
                )


def about_page() -> None:
    section_header(
        "ABOUT",
        "A practical ML project",
        "An end-to-end example that connects image preprocessing, CNN training, evaluation, and an interactive interface.",
    )
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="panel"><h3>Project objective</h3><p class="muted">
            Build a transparent, local web application for exploring image-based
            potato leaf classification. The workflow uses a stratified, duplicate-aware
            train/validation/test split, training-only class weights, and augmentation.
            </p><h3>Methodology</h3><p class="muted">
            RGB images are resized to 256 × 256 and normalized consistently for training
            and inference. An ImageNet-initialized MobileNetV2 is trained with a
            three-class softmax head, then fine-tuned at a low learning rate.</p></div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="panel"><h3>Technologies</h3><p class="muted">
            Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib ·
            Streamlit · Pillow</p><h3>Future enhancements</h3><p class="muted">
            Add more field-collected images, assess performance across lighting and
            devices, calibrate model scores, and offer expert-reviewed guidance for
            agricultural deployment.</p></div>
            """,
            unsafe_allow_html=True,
        )
    st.warning(
        "Model predictions are not a confirmed diagnosis. Verify suspected disease "
        "with a qualified agricultural professional."
    )


with st.sidebar:
    st.markdown("## 🌱 POTATO HEALTH AI")
    st.caption("Deep learning · Leaf screening")
    page = st.radio(
        "Navigation",
        ["Home", "Disease Detection", "Dataset Information", "Model Performance", "About Project"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("A project for educational use")

if page == "Home":
    home_page()
elif page == "Disease Detection":
    detection_page()
elif page == "Dataset Information":
    dataset_page()
elif page == "Model Performance":
    performance_page()
else:
    about_page()
