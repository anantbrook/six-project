from __future__ import annotations

import numpy as np


def load_model_artifacts(model_path, label_path, tf):
    import json
    from pathlib import Path

    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = json.loads(Path(label_path).read_text(encoding='utf-8'))
    if len(class_names) != int(model.output_shape[-1]):
        raise ValueError('The saved model and class label file have different class counts.')
    return model, class_names


def predict_batch(model, batch):
    probabilities = np.asarray(model(batch, training=False))
    if probabilities.ndim != 2 or probabilities.shape[0] != len(batch):
        raise ValueError('Model output must have shape (batch_size, class_count).')
    return probabilities

def make_gradcam(model, batch: np.ndarray, class_index: int, tf):
    backbone = next(
        (
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model) and layer.name != "augmentation"
        ),
        None,
    )
    if backbone is not None:
        feature_layer = next(
            (
                layer
                for layer in reversed(backbone.layers)
                if isinstance(layer, tf.keras.layers.Conv2D)
            ),
            None,
        )
        if feature_layer is None:
            return None
        probe_model = tf.keras.Model(
            backbone.input, [feature_layer.output, backbone.output]
        )
        prefix_layers = model.layers[: model.layers.index(backbone)]
        tail_layers = model.layers[model.layers.index(backbone) + 1 :]
    else:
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
        probe_model = tf.keras.Model(
            feature_layer.input, [feature_layer.output]
        )
        prefix_layers = model.layers[: model.layers.index(feature_layer)]
        tail_layers = model.layers[model.layers.index(feature_layer) + 1 :]
    with tf.GradientTape() as tape:
        values = batch
        for layer in prefix_layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            try:
                values = layer(values, training=False)
            except TypeError:
                values = layer(values)
        probe_outputs = probe_model(values, training=False)
        if backbone is not None:
            feature_map, predictions = probe_outputs
        else:
            feature_map = probe_outputs
            predictions = feature_map
        for layer in tail_layers:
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


def crop_name(label: str) -> str:
    raw_crop = label.split("___", 1)[0].split("__", 1)[0]
    crop_key = raw_crop.replace("_", " ").replace(",", "").strip().lower()
    crop_names = {
        "pepper bell": "Bell pepper",
        "bell pepper": "Bell pepper",
        "corn maize": "Corn",
        "corn": "Corn",
        "cherry": "Cherry",
        "grape": "Grape",
        "orange": "Orange",
        "peach": "Peach",
        "potato": "Potato",
        "soybean": "Soybean",
        "squash": "Squash",
        "strawberry": "Strawberry",
        "tomato": "Tomato",
        "apple": "Apple",
        "blueberry": "Blueberry",
        "raspberry": "Raspberry",
    }
    return crop_names.get(crop_key, crop_key.title())


def short_label(label: str, limit: int = 26) -> str:
    crop = crop_name(label)
    parts = label.split("___", 1)
    condition = parts[1] if len(parts) == 2 else "Healthy"
    condition = condition.replace("__", " ").replace("_", " ").strip()
    condition = "Healthy" if condition.lower() == "healthy" else condition
    text = f"{crop}: {condition}"
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


