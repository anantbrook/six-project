# Plant Disease Detection

Portable TensorFlow notebook and Streamlit app for the plant disease classes available in the local PlantVillage subset. The notebook compares a small CNN baseline with MobileNetV2, EfficientNetB0, ResNet50, and VGG16, then saves every model, metrics, plots, class names, and preprocessing metadata.

## Windows setup

1. Install Python 3.11 or 3.12.
2. Keep one dataset copy in a `PlantVillage` folder inside or beside this project directory. Each class must be a folder containing images.
3. Open `notebooks/plant_disease_detection.ipynb` in Jupyter or Google Colab and run training. A GPU is recommended.
4. The notebook saves the model under `models/` and reports and graphs under `outputs/`.
5. Double-click `run_project.bat` to install dependencies, train all five models when no saved model exists, and start the app.

The first full run takes longer because it installs dependencies, downloads transfer-learning weights, and trains five models. Later runs start the app with the saved best model and expose the benchmark table, score chart, confusion matrices, and per-class results. Run `run_project.bat --retrain` to retrain all models and replace the results. Run `run_project.bat --smoke-test` to validate the five architectures on a small balanced sample with random initialization, then open the app with the smoke-test artifacts.

Run `python -m unittest discover -s tests -v` from this folder for the lightweight app and notebook contract checks. They verify that the app renders its dataset explanation without a trained model and that the notebook parses and exports the class mapping required by the app. They do not train TensorFlow models.

Run `run_project.bat --fast` to train only MobileNetV2, the practical choice on a CPU. It replaces any saved best model and comparison table.

## Google Colab

Upload the project or mount Google Drive, then set `DATA_DIR` in the notebook to the directory directly containing class folders. The notebook also supports uploading a dataset ZIP. Select a GPU runtime for faster training.

The brief describes about 54,000 images and 38 classes. The supplied local folder and ZIP contain 15 classes and 20,638 supported images per copy. The ZIP contains two matching-layout copies, with one extensionless file in each; the notebook audits one copy and does not combine them. The notebook checks readability, exact duplicate content, class counts, and split sizes before training. The app and notebook include a labeled example leaf photo and a class distribution chart with an explanation of the imbalance.

The notebook saves each trained model, the selected model, class names, preprocessing metadata, and generated reports and charts in `models/` and `outputs/`. Predictions and confidence scores are experimental. Treatment recommendations require separate review by a local agriculture expert.

Open `site_preview.html` for a self-contained interactive design preview with a local photo preview, class search, crop filter, and dataset counts. It does not run inference; use the Streamlit app after the notebook has exported trained model weights.
