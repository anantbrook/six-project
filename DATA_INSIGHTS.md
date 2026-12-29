# Data and model insights

## Dataset audit

- One selected PlantVillage tree contains **20,638 supported images** across **15 classes**. All decoded; the audit removed **14 exact same-class duplicates**, leaving **20,624 unique images**. No conflicting-label exact duplicates were found.
- The nested duplicate tree was excluded. The held-out split is stratified: **14,436 train / 3,094 validation / 3,094 test**. Augmentation and class balancing apply only to training data.
- Class counts range from **152 Potato healthy** images to **3,208 Tomato Yellow Leaf Curl Virus** images, a **21.1:1** imbalance. This is why macro scores and per-class results matter alongside accuracy.
- The project brief describes 38 classes and about 54,000 images. The supplied data supports 15 classes; results must not be described as a 38-class solution.

## Full-data model results

| Model | Status | Accuracy | Macro precision | Macro recall | Macro F1 | Test images |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2 | Trained; selected | 90.43% | 90.57% | 90.42% | 90.17% | 3,094 |
| SmallCNN | Not trained on full split | — | — | — | — | — |
| EfficientNetB0 | Not trained on full split | — | — | — | — | — |
| ResNet50 | Not trained on full split | — | — | — | — | — |
| VGG16 | Not trained on full split | — | — | — | — | — |

The >90% accuracy target was met for MobileNetV2 on this held-out split. The four untrained entries are included to show the notebook's intended model set; there is no valid quality ranking for them. Smoke-test metrics use random weights and are pipeline checks only.

The weakest MobileNetV2 test F1 results are **Tomato Early blight (0.753)** and **Tomato Target Spot (0.778)**. Tomato Spider mites and Tomato Septoria are next at about **0.836** F1. Review their confusion-matrix rows and per-class recall before relying on a prediction. This test is from PlantVillage images, not field validation.

## Graphs and visual outputs

| File | What it shows |
|---|---|
| `class_distribution.png` | Uneven image counts across the 15 classes. |
| `model_comparison.png` | Accuracy and macro scores for the trained-model comparison. Currently one full-data model is available. |
| `confusion_matrix_MobileNetV2.png` | Correct and mistaken predictions across held-out classes. |
| `training_curves.png` | MobileNetV2 training and validation accuracy/loss by epoch. |
| `gradcam_*.png` (six images) | Example attention overlays for model review; not proof of diagnosis. |
| `quick_test/model_comparison.png` | Five-architecture smoke run with random weights; not a quality comparison. |
| `quick_test/confusion_matrix_*.png` and `quick_test/training_curves.png` | Smoke-test pipeline outputs only; do not interpret as disease performance. |

## App and artifact notes

The Streamlit app serves the **2.52 MB dynamic-range TFLite model** through LiteRT. It uses 224×224 RGB inputs and the saved class mapping. The 9.87 MB Keras model is retained for training and notebook analysis. The app provides upload/camera prediction, confidence, top alternatives, and crop-aware inspection steps; hosted inference does not provide Grad-CAM or pesticide prescriptions.

The observed hosted example request took about **18 ms** after the app loaded. The separately recorded training-host latency is **433 ms**; hardware and measurement context differ, so these are not a direct benchmark comparison.
