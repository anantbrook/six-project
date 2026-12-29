from __future__ import annotations

import streamlit as st

from ui_common import MODEL_DIR, MODEL_PATH, RESULTS_DIR, model_metadata


st.markdown('<div class="section-label">PROJECT GUIDE</div>', unsafe_allow_html=True)
st.title("How to use Leaf Lens")
st.write("A notebook-led training workflow with a small, local Streamlit app for image review and model evidence.")

metadata = model_metadata()
model_columns = st.columns(3)
best_label = "Smoke test only" if metadata.get("quick_smoke_mode") else metadata.get("best_model", "Not trained")
model_columns[0].metric("Best exported model", best_label)
model_columns[1].metric("Model input", "224 × 224 RGB")
model_columns[2].metric("Classes", len(metadata.get("class_names", [])) or 15)

st.subheader("Run everything on Windows")
st.code("run_project.bat", language="bat")
st.markdown(
    "The launcher prepares the project environment, runs the five-model training and evaluation when needed, "
    "and starts the multi-page app. For a faster single-model run, use `run_project.bat --fast`. "
    "Use `run_project.bat --smoke-test` to validate the pipeline with random weights; its predictions are not meaningful."
)
st.subheader("Notebook and Colab")
st.markdown(
    "Open `notebooks/plant_disease_detection.ipynb`. It audits the dataset, makes a stratified split, trains "
    "SmallCNN, MobileNetV2, EfficientNetB0, ResNet50, and VGG16, compares test metrics, and exports the selected "
    "Keras model plus label mapping and visual reports. In Colab, attach a GPU runtime and set `DATA_DIR` to the "
    "folder directly containing the class folders, or upload a dataset ZIP when prompted."
)
st.subheader("Project artifacts")
artifact_columns = st.columns(2)
with artifact_columns[0]:
    st.markdown(f"**Model folder**  \n`{MODEL_DIR}`")
    st.markdown(f"**Selected model present**  \n{'Yes' if MODEL_PATH.is_file() else 'Not yet'}")
with artifact_columns[1]:
    st.markdown(f"**Evaluation outputs**  \n`{RESULTS_DIR}`")
    st.markdown("Model comparisons, per-class reports, confusion matrices, learning curves, and Grad-CAM examples are written there.")

st.divider()
st.subheader("Reading results responsibly")
st.markdown(
    "- Accuracy above 90% is a project target. The held-out test results determine whether it was reached.\n"
    "- Macro precision, recall, and F1 show how performance varies across uneven class sizes.\n"
    "- Grad-CAM is an attention visualization, not evidence that a diagnosis is correct.\n"
    "- The local data covers 15 classes. It does not satisfy the brief’s 38-class scope.\n"
    "- The app gives confirmation and inspection steps. It does not recommend pesticide products or dosage."
)
st.caption("A model class is not a confirmed field diagnosis. Ask local agricultural extension staff to confirm symptoms and treatment choices.")
