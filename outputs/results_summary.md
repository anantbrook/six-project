# Model results and data insights

Dataset: `C:\project\my all project which ii build\six project\PlantVillage`
Supported files in the selected one-copy tree: 20,638
Images decoded and duplicate-checked: 20,624
Images used in this run: 20,624 across 15 classes.
Stratified train / validation / held-out test split: 14,436 / 3,094 / 3,094.
Class counts range from 152 (Potato: Healthy) to 3,208 (Tomato: YellowLeaf Curl Virus); imbalance ratio 21.1:1.
Best model by macro F1: **MobileNetV2**.
The >90% accuracy target was met on this held-out split.

## Models evaluated in this run

| model       |   accuracy |   macro_precision |   macro_recall |   macro_f1 |   train_seconds |   single_image_latency_ms |
|:------------|-----------:|------------------:|---------------:|-----------:|----------------:|--------------------------:|
| MobileNetV2 |   0.904331 |          0.905699 |       0.904245 |   0.901685 |         704.012 |                   432.923 |

Models not trained in this run: SmallCNN, EfficientNetB0, ResNet50, VGG16.
Scores are from the held-out split and describe only the trained models listed below.

## Lowest per-class F1 scores

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Tomato: Early blight | 0.788 | 0.720 | 0.753 | 150 |
| Tomato: Target Spot | 0.669 | 0.929 | 0.778 | 211 |
| Tomato: Spider mites Two spotted spider mite | 0.927 | 0.761 | 0.836 | 251 |

Interpretation: class sizes are uneven, so read accuracy together with macro precision, macro recall, per-class recall, and the confusion matrix. PlantVillage test results do not establish field-photo performance. Grad-CAM is a visual aid, not proof that a prediction is correct.

## Graphs exported by this run

- `class_distribution.png`
- `model_comparison.png`
- `training_curves.png`
- `confusion_matrix_MobileNetV2.png`
- `gradcam_17680.png`
- `gradcam_19519.png`
- `gradcam_246.png`
- `gradcam_3694.png`
- `gradcam_7866.png`
- `gradcam_9204.png`

The `quick_test/` graphs use random weights and are smoke-test evidence only.