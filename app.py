from __future__ import annotations

import json

import streamlit as st

from ui_common import MODEL_DIR


st.set_page_config(
    page_title="Leaf Lens | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root {
      --leaf: #176b4b; --leaf-dark: #103b2c; --leaf-soft: #e8f3eb;
      --ink: #17221d; --muted: #647169; --line: #dfe8e1; --paper: #fff;
      --canvas: #f5f7f4; --lime: #d4ed78; --shadow: 0 12px 30px rgba(27, 55, 39, .055);
    }
    .block-container { max-width: 1320px; padding-top: 2.1rem; padding-bottom: 4rem; }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #edf4ee 0%, #f3f6f2 100%); border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
    [data-testid="stSidebar"] h3 { color: var(--leaf-dark); letter-spacing: -.04em; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stSidebarNav"] { padding-top: .35rem; }
    [data-testid="stSidebarNav"] a { border-radius: 11px; margin: .12rem 0; transition: background .18s ease, transform .18s ease; }
    [data-testid="stSidebarNav"] a:hover { background: #e2eee5; transform: translateX(2px); }
    [data-testid="stSidebarNav"] a[aria-current="page"] { background: #dcece0; color: var(--leaf-dark); font-weight: 700; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.035em; }
    h1 { line-height: 1.08; }
    p, li { line-height: 1.65; }
    .page-intro { margin: .25rem 0 1.8rem; max-width: 880px; }
    .page-kicker { color: var(--leaf); text-transform: uppercase; letter-spacing: .15em; font-size: .69rem; font-weight: 800; margin-bottom: .55rem; }
    .page-title { color: var(--ink); font-size: clamp(2rem, 3.3vw, 2.8rem); line-height: 1.08; font-weight: 750; letter-spacing: -.055em; margin: 0 0 .65rem; }
    .page-description { color: var(--muted); max-width: 760px; font-size: 1.02rem; line-height: 1.65; margin: 0; }
    .hero { position: relative; overflow: hidden; padding: clamp(1.7rem, 4vw, 3rem); border-radius: 26px; color: white;
      background: radial-gradient(ellipse at 92% 5%, rgba(212,237,120,.21), transparent 34%), linear-gradient(118deg, #103b2c 0%, #176b4b 57%, #3d8b5d 100%);
      box-shadow: 0 20px 44px rgba(22, 75, 49, .16); margin-bottom: 2rem; }
    .hero:after { content: ""; position: absolute; right: -44px; bottom: -112px; width: 270px; height: 270px; border: 1px solid rgba(255,255,255,.11); border-radius: 50%; box-shadow: 0 0 0 35px rgba(255,255,255,.025), 0 0 0 70px rgba(255,255,255,.02); pointer-events: none; }
    .hero h1 { position: relative; z-index: 1; color: white; font-size: clamp(2.25rem, 4.3vw, 3.45rem); max-width: 750px; margin: .55rem 0 .75rem; letter-spacing: -.055em; }
    .hero p { position: relative; z-index: 1; color: #e0eee5; font-size: 1.04rem; line-height: 1.65; margin: 0; max-width: 720px; }
    .eyebrow { color: var(--lime); text-transform: uppercase; letter-spacing: .16em; font-size: .69rem; font-weight: 800; }
    .section-label { color: var(--leaf); font-weight: 800; text-transform: uppercase; letter-spacing: .12em; font-size: .7rem; }
    .result-card { background: var(--paper); border: 1px solid var(--line); border-radius: 18px; padding: 1.25rem 1.35rem; box-shadow: var(--shadow); }
    .result-name { color: var(--ink); font-size: clamp(1.18rem, 2vw, 1.55rem); line-height: 1.3; font-weight: 750; margin: .28rem 0 .35rem; }
    .small-copy { color: var(--muted); font-size: .9rem; }
    div[data-testid="stMetric"] { background: var(--paper); border: 1px solid var(--line); padding: 1.05rem 1.1rem; border-radius: 16px; box-shadow: var(--shadow); transition: transform .18s ease, box-shadow .18s ease; }
    div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 16px 34px rgba(27, 55, 39, .09); }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { color: var(--leaf-dark); letter-spacing: -.045em; }
    div[data-testid="stFileUploader"] { background: var(--paper); border-radius: 18px; border: 1px solid var(--line); padding: .55rem; box-shadow: var(--shadow); }
    div[data-testid="stCameraInput"] { background: var(--paper); border-radius: 18px; border: 1px solid var(--line); padding: .55rem; box-shadow: var(--shadow); }
    [data-testid="stAlert"] { border-radius: 14px; }
    [data-testid="stImage"] img { border-radius: 16px; }
    div.stButton > button, div[data-testid="stBaseButton-primary"] { border-radius: 11px; font-weight: 650; transition: transform .15s ease, box-shadow .15s ease; }
    div.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 7px 16px rgba(27, 55, 39, .10); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
    hr { border-color: var(--line); }
    @media (max-width: 700px) {
      .block-container { padding-top: 1.2rem; padding-left: 1rem; padding-right: 1rem; }
      .hero { border-radius: 20px; }
      .page-title { font-size: 2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🌿 Leaf Lens")
    st.caption("PLANT HEALTH IMAGE LAB")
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
