from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import crop_name, short_label


ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("PLANT_MODEL_DIR", ROOT / "models")).resolve()
RESULTS_DIR = Path(os.environ.get("PLANT_RESULTS_DIR", ROOT / "outputs")).resolve()
ASSET_DIR = ROOT / "assets"
EXAMPLE_PHOTO_PATH = ASSET_DIR / "example_tomato_late_blight.jpg"
CLASS_CHART_PATH = ASSET_DIR / "class_distribution.png"
MODEL_PATH = MODEL_DIR / "best_model_dynamic.tflite"
LABEL_PATH = MODEL_DIR / "class_names.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
MODEL_METRICS_PATH = RESULTS_DIR / "model_comparison.csv"
IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE = 0.55
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def readable_label(label: str) -> str:
    return short_label(label, limit=120)


def page_intro(kicker: str, title: str, description: str) -> None:
    """Render the shared, compact heading used by the information pages."""
    st.markdown(
        f'<header class="page-intro"><div class="page-kicker">{kicker}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<p class="page-description">{description}</p></header>',
        unsafe_allow_html=True,
    )


def care_note(label: str) -> str:
    crop = crop_name(label)
    normalized = label.lower()
    if "healthy" in normalized:
        return f"The model classifies this {crop.lower()} leaf as healthy. Continue routine monitoring."
    if any(token in normalized for token in ("virus", "mosaic", "curl")):
        return (
            f"For this possible {crop.lower()} virus symptom, mark the plant, inspect nearby plants, "
            "and ask your district agriculture extension service to confirm the diagnosis and check vectors."
        )
    if any(token in normalized for token in ("bacterial", "canker")):
        return (
            f"For this possible {crop.lower()} bacterial symptom, photograph both leaf surfaces, "
            "avoid moving plant material between plots, and ask local extension to confirm the cause."
        )
    if any(token in normalized for token in ("mite", "spider")):
        return (
            f"Inspect the underside of nearby {crop.lower()} leaves for mites or webbing and record "
            "how symptoms are spreading before seeking local crop advice."
        )
    return (
        f"Photograph both sides of the {crop.lower()} leaf, inspect nearby plants for similar lesions, "
        "and confirm the cause with local agriculture extension before choosing treatment."
    )


@st.cache_data(show_spinner=False, max_entries=8)
def cached_json(path: str, modified_ns: int) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False, max_entries=16)
def cached_csv(path: str, modified_ns: int, index_col: str | None = None) -> pd.DataFrame:
    return pd.read_csv(path, index_col=index_col)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_file_bytes(path: str, modified_ns: int) -> bytes:
    return Path(path).read_bytes()


def model_metadata() -> dict:
    try:
        return cached_json(str(METADATA_PATH), METADATA_PATH.stat().st_mtime_ns)
    except OSError:
        return {}


@st.cache_resource(max_entries=1, show_spinner="Loading the plant health model…")
def load_artifacts(model_path: str, label_path: str, modified: float):
    import json
    from ai_edge_litert.interpreter import Interpreter

    class_names = json.loads(Path(label_path).read_text(encoding="utf-8"))
    interpreter = Interpreter(model_path=model_path, num_threads=2)
    interpreter.allocate_tensors()
    output_count = int(interpreter.get_output_details()[0]["shape"][-1])
    if len(class_names) != output_count:
        raise ValueError("The saved model and class label file have different class counts.")
    return interpreter, class_names, None


