from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from model_utils import load_model_artifacts, make_gradcam, predict_batch

PROJECT = Path(__file__).resolve().parents[1]


class ModelInferenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.model_path = Path(cls.temp.name) / "smallcnn_test.keras"
        cls.labels_path = Path(cls.temp.name) / "class_names.json"
        cls.class_names = [f"Class_{index}" for index in range(15)]
        inputs = tf.keras.Input((224, 224, 3), name="leaf_rgb_0_255")
        values = tf.keras.layers.Rescaling(1.0 / 255.0, name="cnn_rescaling")(inputs)
        values = tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu", name="test_conv")(values)
        values = tf.keras.layers.GlobalAveragePooling2D()(values)
        outputs = tf.keras.layers.Dense(15, activation="softmax")(values)
        tf.keras.Model(inputs, outputs, name="smallcnn_integration_test").save(cls.model_path)
        cls.labels_path.write_text(json.dumps(cls.class_names), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_load_model_normalization_and_example_inference(self) -> None:
        model, labels = load_model_artifacts(self.model_path, self.labels_path, tf)
        self.assertEqual(labels, self.class_names)
        normalization = model.get_layer("cnn_rescaling")
        self.assertAlmostEqual(float(normalization.scale), 1.0 / 255.0)

        image_path = PROJECT / "assets" / "example_tomato_late_blight.jpg"
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
            batch = np.asarray(image, dtype=np.float32)[None, ...]
        probabilities = predict_batch(model, batch)
        self.assertEqual(probabilities.shape, (1, 15))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)

    def test_gradcam_returns_finite_attention_map(self) -> None:
        model, _ = load_model_artifacts(self.model_path, self.labels_path, tf)
        heatmap = make_gradcam(model, np.zeros((1, 224, 224, 3), dtype=np.float32), 0, tf)
        self.assertIsNotNone(heatmap)
        self.assertTrue(np.isfinite(np.asarray(heatmap)).all())
        self.assertEqual(tuple(heatmap.shape), (224, 224))


if __name__ == "__main__":
    unittest.main()
