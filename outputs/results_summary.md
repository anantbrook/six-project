# Model results summary

Dataset: `C:\project\my all project which ii build\six project\PlantVillage`
Supported files in the selected one-copy tree: 20,638
Images decoded and duplicate-checked in this run: 20,624
Images in this training run: 20,624
Classes: 15
Best model by macro F1: MobileNetV2
The >90% accuracy target was met on this held-out split.

## Model comparison

| model       |   accuracy |   macro_precision |   macro_recall |   macro_f1 |   train_seconds |   single_image_latency_ms |
|:------------|-----------:|------------------:|---------------:|-----------:|----------------:|--------------------------:|
| MobileNetV2 |   0.904331 |          0.905699 |       0.904245 |   0.901685 |         704.012 |                   432.923 |

## Data insight

Full class counts range from 152 to 3208. Review macro F1, per-class recall, and each confusion matrix because class counts are uneven. Results describe one PlantVillage copy and may not transfer to field photos. Grad-CAM highlights influential regions and does not verify correctness.