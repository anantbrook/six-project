from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

from model_utils import predict_batch


PROJECT = Path(__file__).resolve().parents[1]


class ModelInferenceIntegrationTests(unittest.TestCase):
    def test_packaged_litert_model_predicts_example_leaf(self) -> None:
        model_path = PROJECT / "models" / "best_model_dynamic.tflite"
        labels_path = PROJECT / "models" / "class_names.json"
        self.assertTrue(model_path.is_file(), "Packaged LiteRT model is missing")
        class_names = json.loads(labels_path.read_text(encoding="utf-8"))
        interpreter = Interpreter(model_path=str(model_path), num_threads=2)
        interpreter.allocate_tensors()

        image_path = PROJECT / "assets" / "example_tomato_late_blight.jpg"
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
            batch = np.asarray(image, dtype=np.float32)[None, ...]
        probabilities = predict_batch(interpreter, batch)

        self.assertEqual(probabilities.shape, (1, len(class_names)))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertEqual(class_names[int(np.argmax(probabilities[0]))], "Tomato_Late_blight")


if __name__ == "__main__":
    unittest.main()
