# Potato Leaf Disease Detection Using Deep Learning

POTATO HEALTH AI is a local Streamlit application that uses TensorFlow/Keras
MobileNetV2 transfer learning to classify potato leaf photos as Early Blight,
Healthy, or Late Blight. It trains from the existing PlantVillage images in this
project; it does not download or alter a leaf dataset.

> This is an educational screening tool. A model score is not guaranteed
> diagnostic accuracy and is not a substitute for an agricultural expert.

## Technologies

- Python 3.10 or newer
- TensorFlow / Keras
- NumPy and scikit-learn
- Matplotlib
- Streamlit
- Pillow

## Project structure

```text
potato_leaf_disease/
├── PlantVillage/                 # Optional dataset location
├── training/
│   └── PlantVillage/             # Existing dataset location in this workspace
├── models/                       # Trained model and evaluation outputs
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── robust_model_training.py
│   ├── real_world_evaluation.py
│   ├── prediction.py
│   └── evaluation.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The application checks `PlantVillage/`, then `training/PlantVillage/`, so the
dataset already in this workspace can be used without moving or renaming it.

## Expected dataset structure

The folder names may be `Early_Blight`, `Healthy`, and `Late_Blight`, or the
PlantVillage names `Potato___Early_blight`, `Potato___healthy`, and
`Potato___Late_blight`. The application recognizes either naming style:

```text
PlantVillage/
├── Early_Blight/       # or Potato___Early_blight/
├── Healthy/            # or Potato___healthy/
└── Late_Blight/        # or Potato___Late_blight/
```

Supported image formats are JPG, JPEG, PNG, BMP, and WEBP. The three folders
must each contain images.

## Installation (Windows PowerShell)

From the project directory, create and activate a virtual environment, then
install the compatible package ranges:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

TensorFlow uses CPU on native Windows for recent versions. A compatible
TensorFlow-enabled Anaconda environment can also be used by activating it and
running the commands below.

For this workspace, the notebook's working environment is
`C:\Users\prava\anaconda3\python.exe`. The default Windows Store `python`
command currently resolves to a different environment with a broken TensorFlow
installation. To use the already verified environment, run:

```powershell
& 'C:\Users\prava\anaconda3\python.exe' -m pip install -r requirements.txt
```

## Train the model

Run this from the project directory:

```powershell
& 'C:\Users\prava\anaconda3\python.exe' -m src.model_training
```

Training discovers the existing dataset, prints class counts, resizes images to
256 × 256, normalizes pixels to [0, 1], and makes stratified 70%/15%/15%
training, validation, and testing partitions. Identical images (detected by
SHA-256) stay together in one partition. Training-only class weights are
computed from the training partition to address the smaller Healthy class;
validation and test images are not rebalanced or weighted. Augmentation runs
only while training. MobileNetV2 first trains a new classification head with the
ImageNet backbone frozen, then fine-tunes its last layers at a low learning
rate. Batch-normalization layers remain frozen during fine-tuning. The selected
checkpoint maximizes validation macro F1 so all three classes contribute
equally to model selection.

The first training run needs internet access to obtain the official
MobileNetV2 ImageNet weights from TensorFlow/Keras. These are model weights,
not an additional potato-leaf dataset, and are cached outside this project.

Outputs are saved in `models/`:

- `potato_leaf_cnn.keras` — preserved baseline CNN; retraining does not overwrite it
- `evaluation.json` — original baseline evaluation
- `potato_leaf_mobilenetv2.keras` — original transfer-learning model, preserved
- `mobilenetv2_class_names.json` — MobileNetV2 output label order
- `mobilenetv2_evaluation.json` — held-out metrics, confusion matrix, and
  classification report for MobileNetV2
- `model_comparison.json` — baseline and MobileNetV2 metrics on the same held-out
  test images, with metric deltas
- `mobilenetv2_training_curves.png` — training/validation accuracy and loss
- `mobilenetv2_confusion_matrix.png` and
  `model_comparison_confusion_matrix.png` — per-model and side-by-side test matrices

### Train the generalization-focused candidate

The existing CNN and MobileNetV2 artifacts are not overwritten. Train the new
candidate with:

```powershell
& 'C:\Users\prava\anaconda3\python.exe' -m src.robust_model_training
```

This trains a separately named MobileNetV2 using training-only class weights
and modest random flips, rotations, zoom, translation, brightness, and contrast
variation. The ImageNet backbone is frozen for the classification-head stage,
then fine-tuned at a low learning rate with batch normalization frozen. The
best checkpoint is selected by validation macro F1. The test split is used only
for final comparison.

New outputs include `potato_leaf_mobilenetv2_robust.keras`,
`robust_class_names.json`, `robust_mobilenetv2_evaluation.json`,
`robust_model_comparison.json`, and matching curves/confusion-matrix plots.
Comparisons use the same held-out PlantVillage test split for the baseline CNN,
the original MobileNetV2, and the robust candidate. They measure
in-distribution performance only—not real-world generalization.

### Why phone photos can behave differently

The available PlantVillage examples use relatively uniform backgrounds and
consistent framing. Phone photos introduce changes in lighting, background,
distance, angle, focus, and how much of the leaf is visible; the Healthy class
also has substantially fewer training examples. These are plausible domain
shift causes, not proof of a specific failure mechanism.

A small occlusion-sensitivity check on one PlantVillage example per class showed
the largest prediction changes over leaf regions, often around visible
symptoms. This is only a qualitative sanity check on three dataset images: it
does not rule out background shortcuts or establish behavior on field photos.
The augmentation and crop options are intended to improve robustness, but
improvement must be measured on the independent real-world evaluation set
described below.

The app keeps the original MobileNetV2 as its default and falls back to the
baseline CNN if needed. The detection page offers the robust candidate as an
explicit experimental option because it has not been validated on field photos
and scored slightly below the original on the PlantVillage held-out split. The
page also has an optional center crop for photos where one leaf is centered;
this is a basic crop, not automatic leaf segmentation. Keep the whole leaf in
frame, and do not use a crop that cuts off symptoms.

### Independent real-world evaluation

Create a separate labeled folder outside `PlantVillage` (and do not use these
photos for training or model selection):

```text
real_world_photos/
├── Early_Blight/
├── Healthy/
└── Late_Blight/
```

The evaluator checks that this folder is outside PlantVillage and rejects exact
byte duplicates of PlantVillage images or duplicates within the evaluation
folder. It uses the same RGB decode, resize, normalization, and model inference
pipeline as the app and writes per-model classification reports and confusion
matrices. Run from the project directory:

```powershell
& 'C:\Users\prava\anaconda3\python.exe' -m src.real_world_evaluation `
  --data-dir 'D:\potato_photos\real_world_photos' `
  --models baseline mobilenetv2 robust
```

The robust model must have been trained before including `robust`. Results are
saved under `models/real_world_evaluation/`. Do not reuse this evaluation set
for training; collect a different set if iterative tuning is needed.

There are currently no independent real-world images in this project, so
real-world accuracy and any improvement on phone photos remain unknown. For an
initial evaluation, aim for at least 100–200 independently captured,
expert-labeled photos per class, with varied lighting, backgrounds, distances,
orientations, cultivars, and symptom severity. More data is preferable, and
those photos should remain separate from training.

## Run the application

```powershell
& 'C:\Users\prava\anaconda3\python.exe' -m streamlit run app.py
```

Open the local URL printed by Streamlit. The application includes Home, Disease
Detection, Dataset Information, Model Performance, and About Project sections.
The model must be trained before image predictions are available; the interface
will explain how to train it if model files are missing.

## Notes

- Dataset files are never moved, renamed, or deleted by the training code.
- Performance figures are loaded from real evaluation output, not preset values.
- PlantVillage results do not prove field performance; only the independent
  evaluation procedure can measure that, and only on the supplied labeled photos.
- Prediction confidence is the model's output score, not a guarantee of
  correctness or a measure of clinical/agricultural certainty.
