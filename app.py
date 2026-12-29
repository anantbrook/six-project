from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("PLANT_MODEL_DIR", ROOT / "models")).resolve()
MODEL_PATH = MODEL_DIR / "best_model.keras"
LABEL_PATH = MODEL_DIR / "class_names.json"
ASSET_DIR = ROOT / "assets"
EXAMPLE_PHOTO_PATH = ASSET_DIR / "example_tomato_late_blight.jpg"
CLASS_CHART_PATH = ASSET_DIR / "class_distribution.png"
RESULTS_DIR = Path(os.environ.get("PLANT_RESULTS_DIR", ROOT / "outputs")).resolve()
MODEL_METRICS_PATH = RESULTS_DIR / "model_comparison.csv"
IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE = 0.55
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

st.set_page_config(
    page_title="Leaf Lens | Plant Health",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root { --leaf: #176b4b; --leaf-light: #e8f3ed; --ink: #17221d; --muted: #58665e; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stAppViewContainer"] { background: #f7f8f5; }
    [data-testid="stSidebar"] { background: #eef3ee; border-right: 1px solid #dce6de; }
    .hero { padding: 2rem 2.2rem; border-radius: 22px; color: white;
      background: linear-gradient(115deg, #123f31 0%, #176b4b 58%, #3d8b5d 100%); margin-bottom: 1.4rem; }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.1rem); margin: 0 0 .45rem; letter-spacing: -.04em; }
    .hero p { color: #e0eee5; font-size: 1.05rem; margin: 0; max-width: 680px; }
    .eyebrow { color: #c7e7d1; text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; }
    .section-label { color: var(--leaf); font-weight: 700; text-transform: uppercase; letter-spacing: .1em; font-size: .72rem; }
    .result-card { background: white; border: 1px solid #dce6de; border-radius: 16px; padding: 1.15rem 1.25rem; }
    .result-name { color: var(--ink); font-size: 1.16rem; font-weight: 700; margin: .2rem 0; }
    .small-copy { color: var(--muted); font-size: .88rem; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #dce6de; padding: 1rem; border-radius: 14px; }
    div[data-testid="stFileUploader"] { background: white; border-radius: 16px; border: 1px solid #dce6de; padding: .4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(max_entries=1, show_spinner="Loading the plant health model…")
def load_artifacts(model_path: str, label_path: str, modified: float):
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = json.loads(Path(label_path).read_text(encoding="utf-8"))
    if len(class_names) != int(model.output_shape[-1]):
        raise ValueError("The saved model and class label file have different class counts.")
    return model, class_names, tf


def make_gradcam(model, batch: np.ndarray, class_index: int, tf):
    feature_layer = next(
        (
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model) and layer.name != "augmentation"
        ),
        None,
    )
    if feature_layer is None:
        feature_layer = next(
            (
                layer
                for layer in reversed(model.layers)
                if isinstance(layer, tf.keras.layers.Conv2D)
            ),
            None,
        )
    if feature_layer is None:
        return None

    layer_index = model.layers.index(feature_layer)
    inbound = feature_layer._inbound_nodes[0].input_tensors
    layer_input = inbound[0] if isinstance(inbound, (list, tuple)) else inbound
    prefix_model = tf.keras.Model(model.input, layer_input)
    with tf.GradientTape() as tape:
        values = prefix_model(batch, training=False)
        feature_map = feature_layer(values, training=False)
        predictions = feature_map
        for layer in model.layers[layer_index + 1 :]:
            try:
                predictions = layer(predictions, training=False)
            except TypeError:
                predictions = layer(predictions)
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, feature_map)
    if gradients is None:
        return None
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(feature_map[0] * channel_weights, axis=-1), 0)
    return heatmap / (tf.reduce_max(heatmap) + 1e-8)


def readable_label(label: str) -> str:
    return label.replace("___", " — ").replace("__", " — ").replace("_", " ")


def crop_name(label: str) -> str:
    return label.split("___")[0].split("__")[0].split("_")[0].replace("bell", "pepper").title()


def plt_colormap(heatmap: np.ndarray) -> np.ndarray:
    import matplotlib.pyplot as plt

    return plt.get_cmap("turbo")(heatmap)[..., :3]


def care_note(label: str) -> str:
    crop = crop_name(label)
    if "healthy" in label.lower():
        return f"The model classifies this {crop.lower()} leaf as healthy. Continue routine monitoring."
    return (
        f"Inspect nearby {crop.lower()} leaves and compare symptoms. Confirm the result with a local "
        "agriculture expert before choosing treatment."
    )


with st.sidebar:
    st.markdown("### 🌱 Leaf Lens")
    st.caption("A research preview for leaf image classification")
    st.divider()
    st.markdown("**How it works**")
    st.markdown("1. Upload one clear leaf photo.\n2. Review the top three model predictions.\n3. Use the attention map as a visual aid.")
    st.divider()
    st.markdown("**Supported data**")
    st.caption("The model recognizes only the disease and healthy classes represented in its training dataset.")
    st.caption("Use JPG, JPEG, or PNG images up to 15 MB.")
    st.divider()
    st.caption("Model outputs are experimental and do not replace a crop health assessment.")

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Computer vision for crop care</div>
      <h1>See what your leaf may be telling you.</h1>
      <p>Upload a leaf photo to explore the model’s likely class, confidence, and the image regions that influenced its prediction.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

METADATA_PATH = MODEL_DIR / "model_metadata.json"
try:
    smoke_model = json.loads(METADATA_PATH.read_text(encoding="utf-8")).get("quick_smoke_mode", False)
except (OSError, ValueError):
    smoke_model = False
if smoke_model:
    st.error(
        "Smoke-test model loaded: it was trained on a tiny sample with random weights. "
        "Its predictions and scores are meaningless. Run `run_project.bat --fast` to train a real one."
    )

check_tab, results_tab, data_tab = st.tabs(["Check a leaf", "Training results", "Dataset"])

with data_tab:
    if EXAMPLE_PHOTO_PATH.is_file() and CLASS_CHART_PATH.is_file():
        st.markdown('<div class="section-label">Inside the training data</div>', unsafe_allow_html=True)
        st.subheader("The model learns from labeled leaf photos")
        photo_column, chart_column = st.columns([0.8, 1.2], gap="large")
        with photo_column:
            st.image(
                EXAMPLE_PHOTO_PATH,
                caption="Example training image · Tomato late blight",
                width="stretch",
            )
        with chart_column:
            st.markdown("### Class coverage varies")
            st.markdown(
                "The smallest class is **Potato healthy** with 152 images. "
                "The largest is **Tomato yellow leaf curl virus** with 3,208 images. "
                "Uneven counts can hide weak results on smaller classes."
            )
            st.markdown(
                "Training uses class weights. The notebook compares accuracy with macro F1 and per-class scores to show how each class performs."
            )
        st.image(
            CLASS_CHART_PATH,
            caption="Supported image files in each local class",
            width="stretch",
        )
        st.info(
            "This chart shows the 15 supported classes in the current local dataset. The project brief describes 38 classes, so results from this folder cover a smaller subset."
        )

with results_tab:
    if not MODEL_METRICS_PATH.is_file():
        st.info("Model scores appear here after training finishes.")
    if MODEL_METRICS_PATH.is_file():
        try:
            metrics = pd.read_csv(MODEL_METRICS_PATH)
            required_columns = {
                "model", "accuracy", "macro_precision", "macro_recall", "macro_f1"
            }
            if not required_columns.issubset(metrics.columns):
                raise ValueError("The model comparison file is missing required metric columns.")
            st.divider()
            st.markdown('<div class="section-label">Training results</div>', unsafe_allow_html=True)
            st.subheader("Compare the trained models")
            st.caption(
                "Results use the notebook’s held-out test split. Macro scores give each class equal weight."
            )
            metric_columns = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
            st.bar_chart(
                metrics.set_index("model")[metric_columns],
                y_label="Test score",
            )
            st.dataframe(
                metrics,
                hide_index=True,
                column_config={
                    "accuracy": st.column_config.NumberColumn(format="%.3f"),
                    "macro_precision": st.column_config.NumberColumn(format="%.3f"),
                    "macro_recall": st.column_config.NumberColumn(format="%.3f"),
                    "macro_f1": st.column_config.NumberColumn(format="%.3f"),
                    "train_seconds": st.column_config.NumberColumn(format="%.1f s"),
                    "single_image_latency_ms": st.column_config.NumberColumn(format="%.1f ms"),
                },
            )
            selected_model = st.selectbox(
                "Inspect a model’s test results",
                metrics["model"].astype(str).tolist(),
                key="evaluation_model",
            )
            visual_columns = st.columns(2, gap="large")
            confusion_path = RESULTS_DIR / f"confusion_matrix_{selected_model}.png"
            report_path = RESULTS_DIR / f"per_class_report_{selected_model}.csv"
            with visual_columns[0]:
                if confusion_path.is_file():
                    st.image(
                        confusion_path,
                        caption=f"{selected_model} confusion matrix",
                        width="stretch",
                    )
            with visual_columns[1]:
                if report_path.is_file():
                    st.dataframe(
                        pd.read_csv(report_path, index_col=0),
                        height=420,
                    )
            training_curves_path = RESULTS_DIR / "training_curves.png"
            if training_curves_path.is_file():
                st.image(
                    training_curves_path,
                    caption="Training and validation curves for all five models",
                    width="stretch",
                )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"Training results could not be displayed: {exc}")

with check_tab:
    if not MODEL_PATH.is_file() or not LABEL_PATH.is_file():
        st.warning("The trained model is not ready yet.")
        st.markdown(
            "If training is running, refresh this page after it finishes. Otherwise run `run_project.bat --fast` to train. "
            "For Google Colab, run the notebook through its export cell and place `best_model.keras` and `class_names.json` in `models`."
        )
        st.stop()

    try:
        model, class_names, tf = load_artifacts(str(MODEL_PATH), str(LABEL_PATH), MODEL_PATH.stat().st_mtime)
    except Exception as exc:
        st.error(f"The saved model could not be loaded. Run the notebook again to rebuild the model files. Details: {exc}")
        st.stop()

    st.markdown('<div class="section-label">Image check</div>', unsafe_allow_html=True)
    st.subheader("Start with a clear leaf photo")
    st.write("Use a sharp, well-lit image with one leaf filling most of the frame.")
    uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    use_example = EXAMPLE_PHOTO_PATH.is_file() and st.toggle("No photo? Try the example leaf")
    source = uploaded or (EXAMPLE_PHOTO_PATH if use_example else None)

    if source is not None:
        if uploaded is not None and uploaded.size > MAX_UPLOAD_BYTES:
            st.error("This image is larger than 15 MB. Choose a smaller image and try again.")
            st.stop()
        try:
            image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
            resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            batch = np.asarray(resized, dtype=np.float32)[None, ...]
            with st.spinner("Reading the image and preparing the visual explanation…"):
                started = time.perf_counter()
                scores = model(batch, training=False).numpy()[0]
                elapsed_ms = (time.perf_counter() - started) * 1000
                order = np.argsort(scores)[::-1][: min(3, len(class_names))]
                try:
                    heatmap = make_gradcam(model, batch, int(order[0]), tf)
                except Exception:
                    heatmap = None

            st.divider()
            st.markdown('<div class="section-label">Your result</div>', unsafe_allow_html=True)
            left, right = st.columns([1, 1.15], gap="large")
            with left:
                st.image(
                    image,
                    caption="Checked leaf",
                    width="stretch",
                )
            with right:
                top_index = int(order[0])
                confidence = float(scores[top_index])
                st.markdown("#### Most likely class")
                st.markdown(
                    f'<div class="result-card"><div class="result-name">{readable_label(class_names[top_index])}</div>'
                    f'<div class="small-copy">Model confidence · {confidence:.1%}</div></div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(max(confidence, 0.0), 1.0), text="Prediction confidence")
                if confidence < LOW_CONFIDENCE:
                    st.warning("The model is uncertain. Try a sharper photo with one leaf clearly visible.")
                st.info(care_note(class_names[top_index]))

            st.markdown("#### Other likely classes")
            columns = st.columns(len(order))
            for column, index in zip(columns, order):
                with column:
                    st.metric(readable_label(class_names[int(index)]), f"{float(scores[index]):.1%}")

            if heatmap is not None:
                heat = tf.image.resize(heatmap[..., None], IMAGE_SIZE).numpy()[..., 0]
                color_map = (plt_colormap(heat) * 255).astype(np.uint8)
                base = np.asarray(resized, dtype=np.float32)
                overlay = Image.fromarray(np.clip(base * 0.58 + color_map * 0.42, 0, 255).astype(np.uint8))
                st.markdown("#### What influenced the prediction")
                st.caption("Grad-CAM highlights image regions that influenced this model output. It is a visual aid, not proof of a diagnosis.")
                st.image(
                    overlay,
                    caption="Leaf image with model attention overlay",
                    width="stretch",
                )
            else:
                st.caption("The class prediction is available. An attention map could not be created for this model run.")

            st.caption(f"Inference time: {elapsed_ms:.0f} ms · Classes available: {len(class_names)}")
        except (OSError, ValueError, tf.errors.OpError) as exc:
            st.error(f"This image could not be processed. Choose a valid JPG, JPEG, or PNG file. Details: {exc}")

st.divider()
st.caption("PlantVillage images are the training source. Results may differ on field photos, lighting, camera quality, or symptoms not included in the dataset.")
