# Model results summary

Dataset: 20,624 readable unique images from one selected PlantVillage tree; 15 classes. The full-data split is 14,436 training, 3,094 validation, and 3,094 held-out test images. The nested duplicate tree was excluded and 14 exact duplicates removed.

## Trained model

MobileNetV2 is the only full-data trained model in this release. It scored **90.43% accuracy**, **90.57% macro precision**, **90.42% macro recall**, and **90.17% macro F1** on the held-out test set. The 90% accuracy target was met for this split and dataset scope.

The notebook also contains SmallCNN, EfficientNetB0, ResNet50, and VGG16 options, but they have not been trained on the full split. Results in `quick_test/` come from random-weight smoke testing and are pipeline checks, not model-quality results.

## Key data and error insights

- Per-class counts run from 152 Potato healthy images to 3,208 Tomato Yellow Leaf Curl Virus images (21.1:1 imbalance).
- Lowest test F1: Tomato Early blight (0.753), followed by Tomato Target Spot (0.778).
- Accuracy should be read with macro metrics and the confusion matrix because class frequencies and error rates differ.
- PlantVillage results do not establish performance on field photos. The full brief's 38 classes and about 54,000 images are not present in this dataset.

## Graphs

- `class_distribution.png`: class counts and imbalance.
- `model_comparison.png`: held-out classification scores; currently one fully trained model.
- `confusion_matrix_MobileNetV2.png`: held-out prediction errors by class.
- `training_curves.png`: MobileNetV2 training and validation metrics.
- `gradcam_*.png`: six offline attention examples; these are visual aids, not proof of diagnosis.
- `quick_test/model_comparison.png`, `quick_test/confusion_matrix_*.png`, and `quick_test/training_curves.png`: random-weight pipeline checks only.

See [`../DATA_INSIGHTS.md`](../DATA_INSIGHTS.md) for the model-status table and interpretation details.
