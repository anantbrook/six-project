# Project brief comparison

Comparison of `Automated Plant disease.docx` with the current Leaf Lens project. Status reflects the repository and workspace state on 29 December 2026.

## Requirement-by-requirement comparison

| Brief requirement | Status | Current evidence and remaining gap |
|---|---|---|
| PlantVillage dataset of about 54,000 images in 38 classes | Partial | The supplied dataset has 15 classes and 20,638 supported files. The audit found 14 exact duplicates, leaving 20,624 unique images. The other 23 requested classes are not in the supplied data. |
| Resize, normalize, and augment images | Implemented | Inputs are 224 x 224 RGB. The split is made before training augmentation. Training augmentation includes rotation, flips, zoom, contrast, and brightness. |
| Baseline CNN and transfer learning | Implemented as training paths | Five model paths are included: SmallCNN, MobileNetV2, EfficientNetB0, ResNet50, and VGG16. |
| Save a trained model for inference | Not complete | `models/` contains no completed full-data model. Smoke-test weights are random. A MobileNetV2 full-data CPU run was interrupted during fine-tuning; a checkpoint remains under `outputs/checkpoints/`. |
| Accuracy, precision, recall, F1, confusion matrix, and classification report | Pipeline implemented; full results pending | Smoke artifacts exist, but they are not model-quality evidence. Best smoke accuracy was 8.7% and macro-F1 was 0.011. The greater-than-90% target has not been measured. |
| Grad-CAM visualizations | Implemented and smoke-checked | Training and app paths generate attention overlays. Grad-CAM is an explanatory visualization, not evidence that a class is correct. |
| Upload, confidence, and heatmap in a web app | Implemented locally | The four-page Streamlit app supports JPG/JPEG/PNG upload, camera capture, top-three classes, confidence, low-confidence messaging, and Grad-CAM. The local upload flow has been checked. |
| Actionable treatment recommendations | Partial | The app provides crop-aware inspection and confirmation steps. It does not name fungicides or pesticides because product and dosage advice needs crop-, location-, registration-, and label-specific review. |
| Cloud-hosted browser/mobile app | Not complete | The app runs locally and has a responsive mobile layout. Cloud deployment has not been completed. |
| Prediction latency and app responsiveness | Partially checked | Local smoke inference and app responsiveness were checked. Smoke latency is not a production or hosting benchmark. |
| Source, report, model, app, and visual outputs | Partial | Source, notebook workflows, launchers, reports, graphs, confusion matrices, DOCX/PDF report, and presentation script are included. A completed full-data model artifact is still missing. |

## Evaluation caveat

The current trainer compares models using macro-F1 measured on the test split and copies the best-scoring model. Because the test scores participate in model selection, the selected score is comparative evidence rather than a fully independent final estimate. A final acceptance run should select the model using validation results and evaluate once on an independent locked test set.

## Summary

The dataset audit, five-model training workflow, local Streamlit app, visualizations, launcher, and project documentation are in place. The central model-quality deliverable remains pending: complete full-data training and report credible held-out metrics. The brief's full 38-class dataset, cloud deployment, and reviewed crop-specific treatment recommendations also remain open.

## Related project documents

- `SCOPE.md` - dataset scope, model status, and completion gates.
- `PROJECT_STATUS_UPDATE.md` - verified checks and training status.
- `DATA_INSIGHTS.md` - dataset counts, imbalance, split, and smoke-result interpretation.
- `output/doc/plant_disease_detection_project_report.pdf` - readable project report.
- `output/doc/plant_disease_detection_video_presentation_script.pdf` - timed narration and shot list.
