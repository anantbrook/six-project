from __future__ import annotations

import ast
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest


PROJECT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT / "app.py"
NOTEBOOK_PATH = PROJECT / "notebooks" / "plant_disease_detection.ipynb"


class ProjectSmokeTests(unittest.TestCase):
    def test_launcher_dependencies_are_compatible_and_complete(self) -> None:
        requirements = (PROJECT / "requirements.txt").read_text(encoding="utf-8")
        launcher = (PROJECT / "run_project.bat").read_text(encoding="utf-8")
        self.assertIn("tensorflow>=2.17,<2.18", requirements)
        self.assertIn("keras>=3.2,<3.9", requirements)
        self.assertIn("streamlit>=1.50,<1.51", requirements)
        self.assertIn("pyarrow>=12,<25", requirements)
        self.assertIn("ipykernel>=6,<7", requirements)
        self.assertIn("import tensorflow, keras, streamlit, ipykernel", launcher)
        self.assertIn("python train.py", launcher)

    def test_app_renders_dataset_story_without_model(self) -> None:
        previous_model_dir = os.environ.get("PLANT_MODEL_DIR")
        try:
            with TemporaryDirectory() as missing_model_dir:
                os.environ["PLANT_MODEL_DIR"] = missing_model_dir
                app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        finally:
            if previous_model_dir is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous_model_dir

        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        text = "\n".join(element.value for element in app.markdown)
        headings = "\n".join(element.value for element in app.subheader)
        self.assertIn("The model learns from labeled leaf photos", headings)
        self.assertIn("Class coverage varies", text)
        self.assertTrue((PROJECT / "assets" / "example_tomato_late_blight.jpg").is_file())
        self.assertTrue((PROJECT / "assets" / "class_distribution.png").is_file())

    def test_app_renders_five_model_benchmark_when_metrics_exist(self) -> None:
        previous_model_dir = os.environ.get("PLANT_MODEL_DIR")
        previous_results_dir = os.environ.get("PLANT_RESULTS_DIR")
        model_names = ["SmallCNN", "MobileNetV2", "EfficientNetB0", "ResNet50", "VGG16"]
        try:
            with TemporaryDirectory() as temporary_dir:
                results_dir = Path(temporary_dir)
                rows = [
                    "model,accuracy,macro_precision,macro_recall,macro_f1,train_seconds,single_image_latency_ms"
                ]
                rows.extend(
                    f"{name},0.8,0.8,0.8,0.8,10,5" for name in model_names
                )
                (results_dir / "model_comparison.csv").write_text(
                    "\n".join(rows), encoding="utf-8"
                )
                os.environ["PLANT_MODEL_DIR"] = str(results_dir / "missing-model")
                os.environ["PLANT_RESULTS_DIR"] = str(results_dir)
                app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        finally:
            if previous_model_dir is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous_model_dir
            if previous_results_dir is None:
                os.environ.pop("PLANT_RESULTS_DIR", None)
            else:
                os.environ["PLANT_RESULTS_DIR"] = previous_results_dir

        self.assertFalse(app.exception)
        self.assertIn("Compare the trained models", [item.value for item in app.subheader])
        self.assertEqual(app.selectbox[0].options, model_names)

    def test_app_flags_smoke_test_model(self) -> None:
        previous = os.environ.get("PLANT_MODEL_DIR")
        try:
            with TemporaryDirectory() as temporary_dir:
                (Path(temporary_dir) / "model_metadata.json").write_text(
                    '{"quick_smoke_mode": true}', encoding="utf-8"
                )
                os.environ["PLANT_MODEL_DIR"] = temporary_dir
                app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        finally:
            if previous is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous
        self.assertTrue(any("Smoke-test model" in item.value for item in app.error))

    def test_notebook_parses_and_exports_app_contract(self) -> None:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        sources: list[str] = []
        cell_sources: list[str] = []
        for index, cell in enumerate(notebook["cells"]):
            source = "".join(cell.get("source", []))
            cell_sources.append(source)
            if cell["cell_type"] == "code":
                python_source = "\n".join(
                    "" if line.lstrip().startswith(("%", "!")) else line
                    for line in source.splitlines()
                )
                ast.parse(python_source, filename=f"notebook cell {index}")
                sources.append(source)

        combined = "\n".join(sources)
        self.assertIn("MODEL_DIR / 'class_names.json'", combined)
        self.assertIn("'best_model.keras'", combined)
        self.assertIn("RandomBrightness", combined)
        self.assertIn("sample_from_datasets", combined)
        self.assertIn("ModelCheckpoint", combined)
        self.assertIn("stratify=labels", combined)
        for model_name in (
            "SmallCNN",
            "MobileNetV2",
            "EfficientNetB0",
            "ResNet50",
            "VGG16",
        ):
            self.assertIn(model_name, combined)
        paths_cell = next(i for i, source in enumerate(cell_sources) if "paths = np.asarray" in source)
        display_cell = next(i for i, source in enumerate(cell_sources) if "sample_index = next" in source)
        self.assertLess(paths_cell, display_cell)


if __name__ == "__main__":
    unittest.main()
