# Engineering review status update

Date: 2026-12-29

## Verified in this workspace

- The dataset audit found 20,638 supported files in one 15-class copy. It excluded the nested duplicate tree, removed 14 exact duplicates, and retained 20,624 readable unique images.
- A MobileNetV2 transfer-learning model was trained and evaluated on a stratified 14,436 / 3,094 / 3,094 train, validation, and test split.
- Held-out test results: 90.43% accuracy, 90.57% macro precision, 90.42% macro recall, and 90.17% macro F1. This met the >90% target on this split.
- The 9.87 MB Keras model, 2.52 MB dynamic-range TFLite export, class labels, metadata, confusion matrix, per-class report, training curve, class chart, and Grad-CAM examples are in `models/` and `outputs/`.
- The saved model loaded locally, classified the example leaf, and returned a finite Grad-CAM map. Measured CPU inference latency was about 433 ms per image on this host.
- The app supports camera capture, crop-aware short labels, uncertainty messaging, and cautious inspection steps. Its hosted inference uses LiteRT and does not prescribe pesticide products or dosage. Grad-CAM examples remain in the notebook outputs for offline review.
- After the LiteRT change, Streamlit Community Cloud loaded the model successfully. All four pages rendered; the labeled example showed Tomato Late blight at 100.0% displayed confidence with 18 ms observed inference time in one live check.

## Still open

- The brief asks for about 38 classes and 54,000 images; the available subset has 15 classes and 20,638 supported files.
- Only MobileNetV2 was trained for this deployment run. The other four architectures and a full five-model comparison remain pending.
- Field-photo robustness is unverified. The lowest class F1 scores were Tomato Early blight (0.75) and Tomato Target Spot (0.78).
- The initial Community Cloud build crashed while importing TensorFlow on Python 3.14. The app now uses the LiteRT artifact and the rebuilt hosted app passed the live example prediction check.
- Chemical product recommendations need dated, crop- and locale-specific review against applicable labels and registrations.

## Artifacts to review

See `outputs/results_summary.md`, `outputs/model_comparison.csv`, `outputs/per_class_report_MobileNetV2.csv`, `outputs/confusion_matrix_MobileNetV2.png`, and the current report and presentation script in `output/doc/`.

