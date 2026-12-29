# Engineering review status update

Date: 2026-12-29

## Verified in this workspace

- `run_project.bat --smoke-test` completed all five model paths, wrote the comparison/plots/metrics and TFLite dynamic-range export, then started Streamlit. The local app responded with HTTP 200.
- The smoke run used 150 images from the available 15-class dataset and fresh random weights. Its best accuracy was 8.7% and macro-F1 was 0.011. These are pipeline checks only, not model-quality results.
- The complete test suite passed in the project virtual environment: 8 tests, including serialized model loading, explicit SmallCNN rescaling, example-image inference, and finite Grad-CAM.
- The training and notebook paths now have stratified train/validation/test splits, brightness augmentation, uniform class sampling, resumable best-validation checkpoints, and five-model evaluation/export logic.
- The app supports camera capture, crop-aware short labels, uncertainty messaging, and cautious inspection steps. It does not make pesticide product prescriptions.

## Still open

- The supplied dataset is 15 classes / 20,638 supported files; the brief asks for approximately 38 classes / 54,000 images. `SCOPE.md` records this gap and the proposed 15-class scope.
- No full-data result can be inferred from the smoke run. A full MobileNetV2 CPU run was interrupted during fine-tuning. Its best-validation head checkpoint remains under `outputs/checkpoints/`, but there is no completed full-data model or held-out test result yet. Resume/retrain and review the actual metrics before claiming model quality. The >90% target is not guaranteed.
- The full 38-class scope needs the missing data and a provenance/license review.
- Cloud hosting and field-photo validation have not been completed.
- Chemical product recommendations need dated, crop- and locale-specific review against applicable labels and registrations.

## Next acceptance evidence

Review `outputs/` after the full run for the model artifact, test metrics, per-class report, confusion matrix, model latency, and Grad-CAM examples. Confirm results and the 15-class scope before presenting this as a finished classifier.
