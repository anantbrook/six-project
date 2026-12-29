# Plant Disease Detection

Portable TensorFlow training script, Jupyter notebooks, and a multi-page Streamlit app for the plant disease classes available in the local PlantVillage subset. The training notebook compares SmallCNN, MobileNetV2, EfficientNetB0, ResNet50, and VGG16, then exports model artifacts, metrics, plots, class names, and preprocessing metadata for the app.

## Windows setup

1. Install Python 3.11 or 3.12.
2. Keep one dataset copy in a `PlantVillage` folder inside or beside this project directory. Each class must be a folder containing images.
3. Double-click `run_project.bat` to install dependencies, run `train.py` when required model artifacts are missing, and start the app. Use `run_project.bat --check` to verify dependencies, artifacts, notebook checks, and app pages without starting the server. A GPU is recommended for full training.
4. Open `notebooks/plant_disease_detection.ipynb` for full training/evaluation or `notebooks/leaf_lens_streamlit_workflow.ipynb` for the app-oriented workflow in Jupyter or Google Colab.
5. The standalone trainer and notebook save models under `models/` and reports/graphs under `outputs/`. Read [`DATA_INSIGHTS.md`](DATA_INSIGHTS.md) for dataset findings, per-model status, held-out metrics, and a guide to every exported graph, including which smoke-test graphs are not quality results.

Full training may take a long time because it downloads transfer-learning weights and trains five models for up to 20 head epochs plus 8 fine-tuning epochs. Training saves best validation checkpoints under `outputs/checkpoints/` so interrupted runs can resume. The training pipeline samples classes uniformly and applies brightness and geometric/color augmentation after splitting. The app has four pages: leaf diagnosis, model comparison, dataset explorer, and project guide. Run `run_project.bat --retrain` to retrain all models and replace the results. Run `run_project.bat --smoke-test` to validate the five architectures on a small balanced sample with random initialization; the app marks these predictions and scores as smoke-only.

Run `python -m unittest discover -s tests -v` from this folder for the app and notebook checks. They validate the packaged LiteRT model on the included example photo and parse the notebook workflow. They do not train the five architectures.

Run `run_project.bat --fast` to train only MobileNetV2. Use `./run_project.sh` on Linux/macOS for the equivalent cross-platform launcher; `./run_project.sh --check` runs the same verification suite. Fast/retrain runs regenerate the Keras and LiteRT app artifacts plus the comparison table.

## Google Colab

Upload the project or mount Google Drive, then set `DATA_DIR` in the notebook to the directory directly containing class folders. The notebook also supports uploading a dataset ZIP. Select a GPU runtime for faster training.

## Streamlit Community Cloud

The hosted app runs the packaged dynamic-range TFLite artifact through LiteRT, avoiding a TensorFlow import at prediction time on Python 3.14. TensorFlow remains available for notebook training and local Grad-CAM. Keep `app.py` as the app entry point and `requirements.txt` at the repository root. After pushing dependency changes, Streamlit Community Cloud rebuilds its environment.

The brief describes about 54,000 images and 38 classes. The supplied local folder and ZIP contain 15 classes and 20,638 supported images per copy. The ZIP contains two matching-layout copies, with one extensionless file in each; the notebook audits one copy and does not combine them. The notebook checks readability, exact duplicate content, class counts, and split sizes before training. The app and notebook include a labeled example leaf photo and a class distribution chart with an explanation of the imbalance.

The notebook and `train.py` save each trained model, the selected model, class names, preprocessing metadata, optional dynamic-range TFLite weights, and reports/charts. Predictions and confidence scores are experimental. The app provides crop-aware inspection steps and does not prescribe a pesticide; chemical selection needs crop-, district-, and label-specific review.

The current packaged MobileNetV2 was evaluated on 3,094 held-out images: 90.43% accuracy, 90.57% macro precision, 90.42% macro recall, and 90.17% macro F1. This meets the 90% target for the available 15-class PlantVillage subset. It is not field validation or a result for the brief's 38-class scope. The Keras artifact is about 9.87 MB; dynamic-range TFLite export is about 2.52 MB. Only MobileNetV2 was trained for the current deployment release.

Open `site_preview.html` for a self-contained interactive design preview with a local photo preview, class search, crop filter, and dataset counts. It does not run inference; use the Streamlit app after the notebook has exported trained model weights.

## Project documents

Read the current project report and a timed video presentation script in `output/doc/`. Word documents and PDF reading copies include the held-out metrics, per-class results, data audit, deployment artifact sizes, and remaining limits.

## Acceptance scope and known gaps

Read [`SCOPE.md`](SCOPE.md) before presenting results. The supplied project data has 15 classes and 20,638 images, while the brief asks for 38 classes. A real MobileNetV2 model and held-out test results are packaged in `models/` and `outputs/`; the >90% accuracy goal was met on this split. The five-model comparison and field-image validation remain pending.

The mobile app supports camera capture. Full training is resumable and uses class-balanced sampling. The hosted app uses LiteRT for prediction and confidence; Grad-CAM images are generated by the training notebook for offline review.
