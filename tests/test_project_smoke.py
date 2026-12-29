from __future__ import annotations

import ast
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest

from model_utils import crop_name, short_label


PROJECT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT / "app.py"
PAGES = PROJECT / "pages"
NOTEBOOK_PATHS = [
    PROJECT / "notebooks" / "plant_disease_detection.ipynb",
    PROJECT / "notebooks" / "leaf_lens_streamlit_workflow.ipynb",
]


class ProjectSmokeTests(unittest.TestCase):
    def test_launcher_dependencies_and_multipage_navigation(self) -> None:
        requirements = (PROJECT / "requirements.txt").read_text(encoding="utf-8")
        batch = (PROJECT / "run_project.bat").read_text(encoding="utf-8")
        shell = (PROJECT / "run_project.sh").read_text(encoding="utf-8")
        app = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("tensorflow>=2.17,<2.23", requirements)
        self.assertIn("keras>=3.8,<4", requirements)
        self.assertIn("ai-edge-litert>=2.5,<3", requirements)
        self.assertIn("numpy>=2.3,<3", requirements)
        self.assertIn("streamlit>=1.50,<1.51", requirements)
        self.assertIn("python train.py", batch)
        self.assertIn('"--check" goto :check', batch)
        self.assertIn("ai_edge_litert", batch)
        self.assertIn("ai_edge_litert", shell)
        self.assertIn("best_model_dynamic.tflite", batch)
        self.assertIn("best_model_dynamic.tflite", shell)
        self.assertIn("st.navigation", app)
        self.assertNotIn("nbconvert", shell)
        for page in ("diagnose.py", "models.py", "dataset.py", "guide.py"):
            self.assertTrue((PAGES / page).is_file())

    def test_app_router_renders_without_model(self) -> None:
        previous_model_dir = os.environ.get("PLANT_MODEL_DIR")
        try:
            with TemporaryDirectory() as model_dir:
                os.environ["PLANT_MODEL_DIR"] = model_dir
                app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        finally:
            if previous_model_dir is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous_model_dir
        self.assertFalse(app.exception)
        self.assertTrue(any("not ready yet" in item.value for item in app.warning))

    def test_dataset_page_explains_counts_and_scope(self) -> None:
        app = AppTest.from_file(str(PAGES / "dataset.py")).run(timeout=20)
        self.assertFalse(app.exception)
        all_text = "\n".join(item.value for item in app.markdown)
        self.assertIn("20,638 supported image files", all_text)
        self.assertIn("20,624 unique images", all_text)
        self.assertIn("38 classes", all_text)

    def test_model_page_renders_five_model_benchmark_and_smoke_warning(self) -> None:
        previous_model_dir = os.environ.get("PLANT_MODEL_DIR")
        previous_results_dir = os.environ.get("PLANT_RESULTS_DIR")
        names = ["SmallCNN", "MobileNetV2", "EfficientNetB0", "ResNet50", "VGG16"]
        try:
            with TemporaryDirectory() as temp:
                root = Path(temp)
                model_dir, results_dir = root / "model", root / "results"
                model_dir.mkdir()
                results_dir.mkdir()
                (model_dir / "model_metadata.json").write_text(
                    '{"quick_smoke_mode": true}', encoding="utf-8"
                )
                rows = ["model,accuracy,macro_precision,macro_recall,macro_f1,train_seconds,single_image_latency_ms"]
                rows.extend(f"{name},0.8,0.8,0.8,0.8,10,5" for name in names)
                (results_dir / "model_comparison.csv").write_text("\n".join(rows), encoding="utf-8")
                os.environ["PLANT_MODEL_DIR"] = str(model_dir)
                os.environ["PLANT_RESULTS_DIR"] = str(results_dir)
                sys.modules.pop("ui_common", None)
                app = AppTest.from_file(str(PAGES / "models.py")).run(timeout=20)
        finally:
            sys.modules.pop("ui_common", None)
            if previous_model_dir is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous_model_dir
            if previous_results_dir is None:
                os.environ.pop("PLANT_RESULTS_DIR", None)
            else:
                os.environ["PLANT_RESULTS_DIR"] = previous_results_dir
        self.assertFalse(app.exception)
        self.assertTrue(any("Smoke-test results" in item.value for item in app.warning))
        self.assertIn(names, [widget.options for widget in app.selectbox])

    def test_crop_and_short_prediction_labels(self) -> None:
        self.assertEqual(crop_name("Pepper__bell___Bacterial_spot"), "Bell pepper")
        self.assertEqual(short_label("Tomato__Tomato_YellowLeaf__Curl_Virus", limit=40), "Tomato: YellowLeaf Curl Virus")
        self.assertEqual(short_label("Pepper__bell___healthy"), "Bell pepper: Healthy")
        self.assertEqual(short_label("Tomato_Spider_mites_Two_spotted_spider_mite", limit=80), "Tomato: Spider mites Two spotted spider mite")

    def test_notebooks_parse_and_cover_five_models_and_app(self) -> None:
        for notebook_path in NOTEBOOK_PATHS:
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            code_sources = []
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell.get("source", []))
                python_source = "\n".join(
                    "" if line.lstrip().startswith(("%", "!")) else line
                    for line in source.splitlines()
                )
                ast.parse(python_source, filename=f"{notebook_path.name} cell {index}")
                code_sources.append(source)
            combined = "\n".join(code_sources)
            if notebook_path.name == "plant_disease_detection.ipynb":
                for token in ("MODEL_DIR / 'class_names.json'", "RandomBrightness", "sample_from_datasets", "ModelCheckpoint", "stratify=labels", "QUICK_MODE", "best_model_dynamic.tflite", "Grad-CAM", "Models not trained in this run"):
                    self.assertIn(token, combined)
                markdown = "\n".join(
                    "".join(cell.get("source", []))
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "markdown"
                )
                for token in ("90.43% accuracy", "Tomato Early blight", "other four are model options", "SmallCNN", "EfficientNetB0", "ResNet50", "VGG16"):
                    self.assertIn(token, markdown)
            else:
                for token in ("SmallCNN", "MobileNetV2", "EfficientNetB0", "ResNet50", "VGG16", "train.py", "streamlit"):
                    self.assertIn(token, combined)


if __name__ == "__main__":
    unittest.main()
