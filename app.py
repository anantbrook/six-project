from __future__ import annotations

import json

import streamlit as st

from ui_common import MODEL_DIR


st.set_page_config(
    page_title="Leaf Lens | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --leaf: #176b4b; --ink: #17221d; --muted: #58665e; }
    .block-container { max-width: 1260px; padding-top: 1.6rem; padding-bottom: 3rem; }
    [data-testid="stAppViewContainer"] { background: #f7f8f5; }
    [data-testid="stSidebar"] { background: #eef3ee; border-right: 1px solid #dce6de; }
    .hero { padding: 2rem 2.2rem; border-radius: 22px; color: white;
      background: linear-gradient(115deg, #123f31 0%, #176b4b 58%, #3d8b5d 100%); margin-bottom: 1.4rem; }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.1rem); margin: 0 0 .45rem; letter-spacing: -.04em; }
    .hero p { color: #e0eee5; font-size: 1.05rem; margin: 0; max-width: 720px; }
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

with st.sidebar:
    st.markdown("### 🌿 Leaf Lens")
    st.caption("Plant health image lab")
    st.divider()
    metadata_path = MODEL_DIR / "model_metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = {}
    if metadata.get("quick_smoke_mode"):
        st.error("Smoke model · predictions are not meaningful")
    elif (MODEL_DIR / "best_model.keras").is_file():
        st.success("Model artifacts found")
    else:
        st.info("Train a model to enable diagnosis")
    st.caption("15 local classes · research preview")

navigation = st.navigation(
    {
        "Leaf Lens": [
            st.Page("pages/diagnose.py", title="Diagnose a leaf", icon=":material/eco:", default=True),
            st.Page("pages/models.py", title="Model comparison", icon=":material/monitoring:"),
            st.Page("pages/dataset.py", title="Dataset explorer", icon=":material/dataset:"),
            st.Page("pages/guide.py", title="Project guide", icon=":material/menu_book:"),
        ]
    },
    position="sidebar",
)
navigation.run()
