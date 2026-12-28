# Dataset summary

The local `PlantVillage` directory has 15 class folders and 20,638 supported image files. It also contains one extensionless file, which the notebook ignores. The supplied ZIP has two matching-layout copies: `PlantVillage/` and `plantvillage/PlantVillage/`. Each contains 20,638 supported images; the relative filenames and sizes match, and the first three sampled hashes in each class match. The notebook uses one copy only. Counts are uneven: `Potato___healthy` has 152 images, while `Tomato__Tomato_YellowLeaf__Curl_Virus` has 3,208.

The project brief describes about 54,000 images across 38 classes. Those additional classes are not present in the supplied folder or ZIP, so this project reports only the available 15-class subset.

The notebook compares SmallCNN, MobileNetV2, EfficientNetB0, ResNet50, and VGG16. It generates class distribution, training curves for every model, a held-out test metric comparison, a confusion matrix for each model, per-class reports, best-model Grad-CAM examples, and a results summary. Accuracy should be read with macro F1 and per-class recall because the classes are imbalanced. PlantVillage results do not establish performance on field photos. Grad-CAM highlights influential regions and does not prove a prediction is correct.

No model performance is claimed until a full notebook run finishes training and evaluation.
