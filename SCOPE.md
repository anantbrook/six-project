# Dataset and acceptance scope

## Release scope proposal

The user-provided workspace currently contains one usable PlantVillage copy with 15 classes and 20,638 supported image files. The supplied project brief asks for approximately 54,000 images and 38 classes. The extra 23 classes are not in the local folder or archive. This release therefore scopes implementation and verification to the supplied 15-class subset. It does **not** claim delivery against the 38-class requirement until the owner accepts this scope change or provides the complete dataset.

The public TensorFlow Datasets catalog describes a 38-class PlantVillage version with 54,303 images and notes that it excludes a background-without-leaves label. Dataset distributions can differ by edition and preprocessing, so the delivered training set must still be audited after acquisition: [TensorFlow Datasets PlantVillage catalog](https://www.tensorflow.org/datasets/catalog/plant_village).

## Model acceptance status

- The random-weight smoke test proves the five-model training/export/inference path runs. Its accuracy and macro-F1 are not model quality evidence.
- No full-dataset trained model is currently available in `models/`.
- The target above 90% has not been measured. It must be evaluated on the locked held-out test set and reported with macro precision, macro recall, macro F1, and per-class metrics.
- Field-photo performance is also unverified; PlantVillage test performance alone cannot establish field robustness.

## Recommendations policy

The app can give crop-aware inspection and confirmation steps. It does not name or dose fungicides or pesticides. Crop protection advice depends on the confirmed cause, crop stage, district/state guidance, current registration, product label, and local conditions. ICAR describes integrated pest-management modules as location-specific and requiring refinement for local needs: [ICAR plant protection compendium](https://icar.gov.in/sites/default/files/2023-02/Selected-Agricultural-Technologies-A%20Compendium.pdf).

A future chemical recommendation map requires a reviewed source for every supported crop/disease and locale, plus a dated review owner. Until then, the app must not turn a model class into a product prescription.

## Completion gates

1. Obtain/confirm permission and provenance for the full 38-class dataset, or obtain written acceptance of the 15-class scope.
2. Run full training with the new resume checkpoints and balanced class sampling.
3. Review the held-out test results and error examples; do not assume the 90% goal.
4. Validate upload, camera capture, TFLite export, and runtime on the intended deployment platform.
5. Publish to a cloud host only after a real model artifact, dependency compatibility, and model-size limits are verified.
