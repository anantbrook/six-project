# Dataset summary

The selected local `PlantVillage` tree contains 15 class folders and 20,638 supported files. The audit found 20,637 JPEGs and one PNG, all 256×256. All files decoded successfully. It found and removed 14 exact same-class duplicates, leaving 20,624 unique usable images; no exact duplicates had conflicting labels. The nested `PlantVillage/PlantVillage` tree has matching relative filenames and sizes and matching sampled hashes, so it is excluded from the run.

Class counts are uneven: `Potato___healthy` has 152 unique images, while `Tomato__Tomato_YellowLeaf__Curl_Virus` has 3,208. The full-data stratified split is 14,436 training / 3,094 validation / 3,094 held-out test images. Training oversamples classes uniformly inside the training split only.

The project brief describes about 54,000 images across 38 classes. Those additional classes are not present in the supplied folder or ZIP, so this project reports only the available 15-class subset until a scope decision or complete dataset is provided.

The notebook compares SmallCNN, MobileNetV2, EfficientNetB0, ResNet50, and VGG16. It generates class distribution, training curves for every model, a held-out test metric comparison, a confusion matrix for each model, per-class reports, best-model Grad-CAM examples, and a results summary. Accuracy should be read with macro F1 and per-class recall because the classes are imbalanced. PlantVillage results do not establish performance on field photos. Grad-CAM highlights influential regions and does not prove a prediction is correct.

The five-model smoke test used only 150 images and random initial weights. Its best accuracy was 8.7% and macro-F1 was 0.011, so it verifies the pipeline only. A full MobileNetV2 run against all 20,624 unique images is in progress; no quality claim should be made until its held-out metrics and artifacts are reviewed.
