"""Standalone training and evaluation pipeline generated from the documented notebook.
Run from the project root with Python 3.11 or 3.12.
"""

import matplotlib
matplotlib.use('Agg')

# ---- notebook code cell 2 ----
# Notebook-only setup command omitted from standalone runner.

# ---- notebook code cell 4 ----
import gc
import hashlib
import json
import os
import random
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import Image as NotebookImage, Markdown, display
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
IMAGE_SIZE = (224, 224)
QUICK_MODE = os.environ.get('PLANT_QUICK_MODE') == '1'
BATCH_SIZE = 8 if QUICK_MODE else 32
EPOCHS = 1 if QUICK_MODE else int(os.environ.get('PLANT_EPOCHS', '20'))
FINE_TUNE_EPOCHS = 0 if QUICK_MODE else int(os.environ.get('PLANT_FINE_TUNE_EPOCHS', '8'))
MAX_PER_CLASS = 10 if QUICK_MODE else None
AUTOTUNE = tf.data.AUTOTUNE
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Avoid grabbing all GPU memory before the input pipeline is ready.
for gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
print('TensorFlow:', tf.__version__)
print('Visible GPUs:', tf.config.list_physical_devices('GPU'))
print('Quick smoke mode:', QUICK_MODE)

# ---- notebook code cell 7 ----
# Optional in Google Colab when the dataset is stored in Drive. Uncomment all three lines.
# from google.colab import drive
# drive.mount('/content/drive')
# DATA_DIR=Path('/content/drive/MyDrive/PlantVillage')

# ---- notebook code cell 8 ----
PROJECT_DIR = Path.cwd().resolve()
for candidate_root in (PROJECT_DIR, *PROJECT_DIR.parents):
    if (candidate_root / 'app.py').is_file() and (candidate_root / 'notebooks').is_dir():
        PROJECT_DIR = candidate_root
        break
DATA_DIR = globals().get('DATA_DIR') or os.environ.get('PLANT_DATA_DIR')
OUTPUT_DIR = PROJECT_DIR / 'outputs' / 'quick_test' if QUICK_MODE else PROJECT_DIR / 'outputs'
MODEL_DIR = OUTPUT_DIR / 'models' if QUICK_MODE else PROJECT_DIR / 'models'
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
MODEL_DIR.mkdir(exist_ok=True, parents=True)

if DATA_DIR is None:
    # nbconvert may start kernels in the notebook directory, while local users
    # and Colab can start from several different working directories.
    candidates = []
    for base in (PROJECT_DIR, *PROJECT_DIR.parents):
        candidates.extend((base / 'PlantVillage', base / 'plantvillage' / 'PlantVillage'))
    candidates.extend((
        Path('/content/PlantVillage'),
        Path('/content/drive/MyDrive/PlantVillage'),
    ))
    DATA_DIR = next((candidate for candidate in candidates if candidate.is_dir()), None)

if DATA_DIR is None:
    try:
        from google.colab import files
        uploads = files.upload()
        zip_path = next((Path(name) for name in uploads if name.lower().endswith('.zip')), None)
    except ImportError:
        zip_path = None
    if zip_path is None:
        raise FileNotFoundError('Set DATA_DIR to a dataset folder or upload a ZIP in Colab.')
    unpack = Path('/content/plant_data').resolve()
    unpack.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        root = unpack.resolve()
        for member in archive.infolist():
            destination = (unpack / member.filename).resolve()
            if destination != root and root not in destination.parents:
                raise ValueError(f'Unsafe path in dataset ZIP: {member.filename}')
        archive.extractall(unpack)
    DATA_DIR = unpack

DATA_DIR = Path(DATA_DIR).resolve()
print('Searching for class folders under', DATA_DIR)

# ---- notebook code cell 10 ----
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}

def class_folders(root: Path):
    return sorted(
        folder for folder in root.iterdir()
        if folder.is_dir() and any(
            item.is_file() and item.suffix.lower() in EXTENSIONS
            for item in folder.iterdir()
        )
    )

folders = class_folders(DATA_DIR)
if not folders:
    candidates = [DATA_DIR, *(path for path in DATA_DIR.rglob('*') if path.is_dir())]
    found = [(candidate, class_folders(candidate)) for candidate in candidates]
    found = [(candidate, found_folders) for candidate, found_folders in found if found_folders]
    if not found:
        raise FileNotFoundError(f'No image class folders were found beneath {DATA_DIR}.')
    # Prefer the class-folder set with the most classes; break ties by full path for repeatability.
    DATA_DIR, folders = sorted(found, key=lambda item: (-len(item[1]), str(item[0]).lower()))[0]

class_names = [folder.name for folder in folders]
records = [
    (image_path, label)
    for label, folder in enumerate(folders)
    for image_path in sorted(folder.iterdir())
    if image_path.is_file() and image_path.suffix.lower() in EXTENSIONS
]
print(f'Candidate scope before decode: {len(class_names)} classes, {len(records):,} supported image files.')
print('Selected data root:', DATA_DIR)

# ---- notebook code cell 11 ----
# Full runs decode/hash every candidate. Smoke runs first select a deterministic,
# balanced sample so the launcher can validate training and export quickly.
candidate_records = list(records)
candidate_file_count = len(candidate_records)
candidate_counts = pd.Series([label for _, label in candidate_records]).value_counts().reindex(
    range(len(class_names)), fill_value=0
)
if MAX_PER_CLASS:
    rng = np.random.default_rng(SEED)
    sampled_records = []
    for label in range(len(class_names)):
        class_records = [record for record in candidate_records if record[1] == label]
        selected_indices = rng.choice(
            len(class_records), size=min(MAX_PER_CLASS, len(class_records)), replace=False
        )
        sampled_records.extend(class_records[int(index)] for index in selected_indices)
    candidate_records = sampled_records

valid_by_hash = defaultdict(list)
bad_files = []
image_formats = defaultdict(int)
image_dimensions = []
for image_path, label in candidate_records:
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            image_formats[image.format] += 1
            image_dimensions.append(image.size)
        digest = hashlib.sha256()
        with image_path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        valid_by_hash[digest.hexdigest()].append((image_path, label))
    except (OSError, SyntaxError, ValueError) as error:
        bad_files.append({'path': str(image_path), 'error': str(error)})

same_class_duplicates = []
conflicting_duplicates = []
records = []
for digest, matching_records in valid_by_hash.items():
    matching_records = sorted(matching_records, key=lambda row: str(row[0]).lower())
    labels_in_group = {label for _, label in matching_records}
    if len(labels_in_group) > 1:
        conflicting_duplicates.extend((path, label, digest) for path, label in matching_records)
    else:
        records.append(matching_records[0])
        same_class_duplicates.extend((path, label, digest) for path, label in matching_records[1:])

if conflicting_duplicates:
    conflicting_paths = {str(path) for path, _, _ in conflicting_duplicates}
    records = [(path, label) for path, label in records if str(path) not in conflicting_paths]

duplicate_rows = [
    {'path': str(path), 'class': class_names[label], 'sha256': digest,
     'action': 'excluded_conflicting_labels'}
    for path, label, digest in conflicting_duplicates
]
duplicate_rows += [
    {'path': str(path), 'class': class_names[label], 'sha256': digest,
     'action': 'same_class_duplicate_removed'}
    for path, label, digest in same_class_duplicates
]
pd.DataFrame(duplicate_rows, columns=['path', 'class', 'sha256', 'action']).to_csv(
    OUTPUT_DIR / 'duplicate_image_audit.csv', index=False
)
if not records:
    raise ValueError('No readable unique images remain after the data audit.')

if QUICK_MODE:
    full_counts = candidate_counts
else:
    full_counts = pd.Series([label for _, label in records]).value_counts().reindex(
        range(len(class_names)), fill_value=0
    )
full_count_df = pd.DataFrame({'class': class_names, 'images': full_counts.to_numpy()})
full_records = list(records)
print('Unreadable files excluded in this run:', len(bad_files))
print('Exact same-class duplicates removed in this run:', len(same_class_duplicates))
print('Exact duplicates with conflicting labels excluded in this run:', len(conflicting_duplicates))
print('Image formats:', dict(image_formats))
print('Image dimensions (min width/height to max width/height):',
      (min(width for width, _ in image_dimensions), min(height for _, height in image_dimensions)), 'to',
      (max(width for width, _ in image_dimensions), max(height for _, height in image_dimensions)))
if QUICK_MODE:
    print(f'Quick audit: {len(full_records):,} readable sampled images from {candidate_file_count:,} supported files.')
else:
    print(f'Full audit: {len(full_records):,} readable unique images from {candidate_file_count:,} supported files.')
display(full_count_df)
paths = np.asarray([str(image_path) for image_path, _ in records])
labels = np.asarray([label for _, label in records], dtype=np.int32)
print('Unreadable files excluded:', len(bad_files))
print('Exact same-class duplicates removed:', len(same_class_duplicates))
print('Exact duplicates with conflicting labels excluded:', len(conflicting_duplicates))
print('Image formats:', dict(image_formats))
print('Image dimensions (min width/height to max width/height):',
      (min(width for width, _ in image_dimensions), min(height for _, height in image_dimensions)), 'to',
      (max(width for width, _ in image_dimensions), max(height for _, height in image_dimensions)))
print(f'Unique usable scope: {len(class_names)} classes and {len(full_records):,} images in one data copy.')
print(f'Training scope for this run: {len(records):,} images; full class counts are shown below.')
display(full_count_df)

# ---- notebook code cell 12 ----
full_count_df.to_csv(OUTPUT_DIR / 'class_counts.csv', index=False)

def compact_class_label(raw_label):
    crop_raw = raw_label.split('___', 1)[0]
    if '___' not in raw_label and '__' in raw_label:
        crop_raw = raw_label.split('__', 1)[0]
    elif '___' not in raw_label and '__' not in raw_label and '_' in raw_label:
        crop_raw = raw_label.split('_', 1)[0]
    crop_key = ' '.join(crop_raw.replace('__', ' ').replace('_', ' ').lower().split())
    crop = {'pepper bell': 'Bell pepper', 'pepper': 'Pepper', 'tomato': 'Tomato', 'potato': 'Potato'}.get(crop_key, crop_key.title())
    if '___' in raw_label:
        condition = raw_label.split('___', 1)[1]
    elif '__' in raw_label:
        condition = raw_label.split('__', 1)[1]
    elif '_' in raw_label:
        condition = raw_label.split('_', 1)[1]
    else:
        condition = 'Healthy'
    condition = ' '.join(condition.replace('__', ' ').replace('_', ' ').split())
    if condition.lower().startswith(crop.lower() + ' '):
        condition = condition[len(crop):].strip()
    if condition.lower() == 'bell healthy':
        condition = 'Healthy'
    elif condition.lower().startswith('bell '):
        condition = condition[5:]
    return f'{crop}: {condition}'

fig, ax = plt.subplots(figsize=(12, max(5, len(class_names) * 0.36)))
order = np.argsort(full_counts.to_numpy())
chart_labels = [compact_class_label(class_names[index]) for index in order]
chart_values = full_counts.to_numpy()[order]
bars = ax.barh(chart_labels, chart_values, color='#287a57', height=0.68)
ax.bar_label(bars, fmt='{:,.0f}', padding=5, fontsize=9, color='#273a31')
chart_scope = 'supported file counts (smoke audit)' if QUICK_MODE else 'unique usable images after audit'
ax.set_title(f'PlantVillage class coverage · {len(class_names)} local classes · {int(full_counts.sum()):,} images · {chart_scope}', loc='left', pad=16, fontweight='bold')
ax.set_xlabel('Full-tree supported files per class' if QUICK_MODE else 'Unique images after decode and duplicate audit')
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.grid(axis='x', alpha=0.18)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'class_distribution.png', dpi=170, bbox_inches='tight')
plt.show()

# ---- notebook code cell 14 ----
sample_index = next(
    (index for index, label in enumerate(labels) if 'Late_blight' in class_names[int(label)]),
    0,
)
smallest = full_count_df.loc[full_count_df['images'].idxmin()]
largest = full_count_df.loc[full_count_df['images'].idxmax()]
display(Markdown(
    f"Labeled example: **{class_names[int(labels[sample_index])]}**. "
    f"Smallest class: **{int(smallest['images']):,}** images ({smallest['class']}); "
    f"largest class: **{int(largest['images']):,}** images ({largest['class']})."
))
display(NotebookImage(filename=paths[sample_index], width=420))
display(NotebookImage(filename=str(OUTPUT_DIR / 'class_distribution.png'), width=900))

# ---- notebook code cell 16 ----
# Find known duplicate-copy locations without mixing the copies into one dataset.
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

possible_copies = [
    DATA_DIR / 'PlantVillage',
    DATA_DIR.parent / 'PlantVillage',
    DATA_DIR.parent / 'plantvillage' / 'PlantVillage',
]
seen_roots = {DATA_DIR.resolve()}
for duplicate_root in possible_copies:
    if not duplicate_root.is_dir() or duplicate_root.resolve() in seen_roots:
        continue
    duplicate_folders = class_folders(duplicate_root)
    if not duplicate_folders:
        continue
    seen_roots.add(duplicate_root.resolve())
    duplicate_map = {folder.name: folder for folder in duplicate_folders}
    source_map = {folder.name: folder for folder in folders}
    layout_matches = set(source_map) == set(duplicate_map)
    size_matches = layout_matches
    hashes_match = layout_matches
    for class_name in sorted(set(source_map) & set(duplicate_map)):
        source_files = {
            item.name: item for item in source_map[class_name].iterdir()
            if item.is_file() and item.suffix.lower() in EXTENSIONS
        }
        duplicate_files = {
            item.name: item for item in duplicate_map[class_name].iterdir()
            if item.is_file() and item.suffix.lower() in EXTENSIONS
        }
        layout_matches &= set(source_files) == set(duplicate_files)
        size_matches &= set(source_files) == set(duplicate_files) and all(
            source_files[name].stat().st_size == duplicate_files[name].stat().st_size
            for name in set(source_files) & set(duplicate_files)
        )
        sample_names = sorted(source_files)[:3]
        hashes_match &= set(sample_names).issubset(duplicate_files) and all(
            sha256_file(source_files[name]) == sha256_file(duplicate_files[name])
            for name in sample_names if name in duplicate_files
        )
    print('Duplicate tree:', duplicate_root)
    print('  same class/file names:', layout_matches)
    print('  same file sizes:', size_matches)
    print('  first three sample hashes match in every class:', hashes_match)
    print('  duplicate tree is not included in this run.')

class_counts = np.bincount(labels, minlength=len(class_names))
if np.any(class_counts < 3):
    too_small = {class_names[i]: int(count) for i, count in enumerate(class_counts) if count < 3}
    raise ValueError(f'At least 3 training examples per class are required for stratified split: {too_small}')
indices = np.arange(len(paths))
train_idx, remainder_idx = train_test_split(
    indices, test_size=0.30, random_state=SEED, stratify=labels
)
val_idx, test_idx = train_test_split(
    remainder_idx, test_size=0.50, random_state=SEED, stratify=labels[remainder_idx]
)
print(f'Train / validation / test: {len(train_idx):,} / {len(val_idx):,} / {len(test_idx):,}')

# ---- notebook code cell 18 ----
def load_item(path, label):
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(tf.cast(image, tf.float32), IMAGE_SIZE, antialias=True)
    return image, label

def make_dataset(indices, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths[indices], labels[indices]))
    if training:
        dataset = dataset.shuffle(
            min(len(indices), 4096), seed=SEED, reshuffle_each_iteration=True
        )
    return dataset.map(load_item, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)

def make_balanced_training_dataset(indices):
    # Sample classes uniformly with replacement. This exposes minority classes
    # more often without making each epoch several times longer.
    class_datasets = []
    for class_id in range(len(class_names)):
        class_indices = indices[labels[indices] == class_id]
        if not len(class_indices):
            raise ValueError(f'Training split has no samples for class {class_names[class_id]}.')
        class_data = tf.data.Dataset.from_tensor_slices(
            (paths[class_indices], labels[class_indices])
        )
        class_data = class_data.shuffle(
            len(class_indices), seed=SEED + class_id, reshuffle_each_iteration=True
        ).repeat().map(load_item, num_parallel_calls=AUTOTUNE)
        class_datasets.append(class_data)
    sampled = tf.data.Dataset.sample_from_datasets(
        class_datasets, weights=[1 / len(class_datasets)] * len(class_datasets), seed=SEED
    )
    return sampled.batch(BATCH_SIZE).prefetch(AUTOTUNE)

train_ds = make_balanced_training_dataset(train_idx)
TRAIN_STEPS = max(1, int(np.ceil(len(train_idx) / BATCH_SIZE)))
val_ds = make_dataset(val_idx)
test_ds = make_dataset(test_idx)

ALL_MODELS = ['SmallCNN', 'MobileNetV2', 'EfficientNetB0', 'ResNet50', 'VGG16']
MODEL_NAMES = [name.strip() for name in os.environ.get('PLANT_MODELS', ','.join(ALL_MODELS)).split(',') if name.strip()]
if not MODEL_NAMES or any(name not in ALL_MODELS for name in MODEL_NAMES):
    raise ValueError(f'PLANT_MODELS must be selected from {ALL_MODELS}.')
RESUME = os.environ.get('PLANT_RESUME', '1') != '0' and not QUICK_MODE
CHECKPOINT_DIR = OUTPUT_DIR / 'checkpoints'
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def build_model(name):
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.12),
        tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name='augmentation')
    inputs = tf.keras.Input((*IMAGE_SIZE, 3), name='leaf_rgb_0_255')
    values = augmentation(inputs)
    backbone = None

    if name == 'SmallCNN':
        values = tf.keras.layers.Rescaling(1 / 255, name='cnn_rescaling')(values)
        for filters in (32, 64, 128):
            values = tf.keras.layers.Conv2D(
                filters, 3, padding='same', activation='relu'
            )(values)
            values = tf.keras.layers.MaxPooling2D()(values)
        values = tf.keras.layers.GlobalAveragePooling2D()(values)
        values = tf.keras.layers.Dropout(0.30)(values)
    else:
        applications = {
            'MobileNetV2': tf.keras.applications.MobileNetV2,
            'EfficientNetB0': tf.keras.applications.EfficientNetB0,
            'ResNet50': tf.keras.applications.ResNet50,
            'VGG16': tf.keras.applications.VGG16,
        }
        weights = None if QUICK_MODE else 'imagenet'
        backbone = applications[name](
            include_top=False, weights=weights, input_shape=(*IMAGE_SIZE, 3)
        )
        backbone.trainable = False
        if name == 'MobileNetV2':
            values = tf.keras.layers.Rescaling(
                scale=1 / 127.5, offset=-1, name='mobilenetv2_preprocessing'
            )(values)
        elif name in {'ResNet50', 'VGG16'}:
            # Caffe preprocessing: RGB -> BGR, then subtract ImageNet channel means.
            reverse_rgb = np.eye(3, dtype=np.float32)[::-1].reshape(1, 1, 3, 3)
            channel_bias = np.array([-103.939, -116.779, -123.680], dtype=np.float32)
            values = tf.keras.layers.Conv2D(
                filters=3,
                kernel_size=1,
                use_bias=True,
                trainable=False,
                kernel_initializer=tf.keras.initializers.Constant(reverse_rgb),
                bias_initializer=tf.keras.initializers.Constant(channel_bias),
                name=f'{name.lower()}_preprocessing',
            )(values)
        # EfficientNetB0 embeds its own rescaling/normalization layers.
        values = backbone(values, training=False)
        values = tf.keras.layers.GlobalAveragePooling2D()(values)
        values = tf.keras.layers.Dropout(0.25)(values)

    outputs = tf.keras.layers.Dense(
        len(class_names), activation='softmax', name='class_probabilities'
    )(values)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model, backbone

# ---- notebook code cell 20 ----
trained = {}
rows = []
latency_sample = next(iter(test_ds))[0][:1]
for name in MODEL_NAMES:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model, backbone = build_model(name)
    head_checkpoint = CHECKPOINT_DIR / f'{name}.head.weights.h5'
    if RESUME and head_checkpoint.is_file():
        print(f'Resuming {name} head from {head_checkpoint}')
        model.load_weights(head_checkpoint)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor='val_loss'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=2, factor=0.3, monitor='val_loss'
        ),
        tf.keras.callbacks.ModelCheckpoint(
            head_checkpoint, monitor='val_loss', save_best_only=True,
            save_weights_only=True,
        ),
    ]
    started = time.perf_counter()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks,
        steps_per_epoch=TRAIN_STEPS, verbose=1,
    )
    if backbone is not None and FINE_TUNE_EPOCHS:
        backbone.trainable = True
        for layer_index, layer in enumerate(backbone.layers):
            layer.trainable = (
                layer_index >= len(backbone.layers) - 50
                and not isinstance(layer, tf.keras.layers.BatchNormalization)
            )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss='sparse_categorical_crossentropy', metrics=['accuracy'],
        )
        fine_tune_checkpoint = CHECKPOINT_DIR / f'{name}.finetune.weights.h5'
        if RESUME and fine_tune_checkpoint.is_file():
            print(f'Resuming {name} fine-tuning from {fine_tune_checkpoint}')
            model.load_weights(fine_tune_checkpoint)
        fine_tune_callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, monitor='val_loss'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=2, factor=0.3, monitor='val_loss'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                fine_tune_checkpoint, monitor='val_loss', save_best_only=True,
                save_weights_only=True,
            ),
        ]
        fine_tune_history = model.fit(
            train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS,
            callbacks=fine_tune_callbacks, steps_per_epoch=TRAIN_STEPS, verbose=1,
        )
        for key in history.history:
            history.history[key] += fine_tune_history.history.get(key, [])

    train_seconds = time.perf_counter() - started
    probabilities = model.predict(test_ds, verbose=0)
    predictions = probabilities.argmax(axis=1)
    truth = labels[test_idx]
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average='macro', zero_division=0
    )
    for _ in range(2):
        model(latency_sample, training=False).numpy()
    latency_started = time.perf_counter()
    for _ in range(10):
        model(latency_sample, training=False).numpy()
    latency_ms = (time.perf_counter() - latency_started) * 100
    rows.append({
        'model': name,
        'accuracy': accuracy_score(truth, predictions),
        'macro_precision': precision,
        'macro_recall': recall,
        'macro_f1': f1,
        'train_seconds': train_seconds,
        'single_image_latency_ms': latency_ms,
    })
    trained[name] = {'history': history.history, 'pred': predictions, 'probs': probabilities}
    model.save(MODEL_DIR / f'{name}.keras')
    report = classification_report(
        truth, predictions, target_names=class_names, zero_division=0
    )
    print(f'\n{name} held-out report\n{report}')
    del model, backbone, history, probabilities, predictions
    gc.collect()
    tf.keras.backend.clear_session()

metrics = pd.DataFrame(rows).sort_values('macro_f1', ascending=False).reset_index(drop=True)
best_name = str(metrics.iloc[0]['model'])
shutil.copy2(MODEL_DIR / f'{best_name}.keras', MODEL_DIR / 'best_model.keras')
(MODEL_DIR / 'class_names.json').write_text(
    json.dumps(class_names, ensure_ascii=False, indent=2), encoding='utf-8'
)
(MODEL_DIR / 'model_metadata.json').write_text(json.dumps({
    'best_model': best_name,
    'models_compared': MODEL_NAMES,
    'image_size': list(IMAGE_SIZE),
    'color_mode': 'RGB',
    'input_dtype': 'float32',
    'preprocessing': 'embedded in each saved Keras model',
    'class_names_file': 'class_names.json',
    'quick_smoke_mode': QUICK_MODE,
    'test_metrics': {key: float(metrics.iloc[0][key]) for key in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')},
}, indent=2), encoding='utf-8')

best_model = tf.keras.models.load_model(MODEL_DIR / 'best_model.keras', compile=False)
# Dynamic-range quantization compresses weights for lightweight inference.
# The full-precision Keras artifact remains the reference model.
try:
    converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    lite_bytes = converter.convert()
    lite_path = MODEL_DIR / 'best_model_dynamic.tflite'
    lite_path.write_bytes(lite_bytes)
    print(f'Dynamic-range TFLite export: {lite_path.stat().st_size / 1_000_000:.1f} MB')
except Exception as error:
    print(f'Optional TFLite conversion failed; Keras model remains available: {type(error).__name__}: {error}')
display(metrics)
metrics.to_csv(OUTPUT_DIR / 'model_comparison.csv', index=False)
metrics.to_json(OUTPUT_DIR / 'all_model_metrics.json', orient='records', indent=2)

# ---- notebook code cell 22 ----
metric_columns = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
ax = metrics.set_index('model')[metric_columns].plot.bar(
    figsize=(12, 6), ylim=(0, 1), rot=15, width=0.78
)
ax.set_title('Smoke-test comparison · random weights · not model quality' if QUICK_MODE else 'Held-out test comparison across trained models')
ax.set_ylabel('Score')
ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'model_comparison.png', dpi=160)
plt.show()

figure, axes = plt.subplots(len(trained), 2, figsize=(13, 3.2 * len(trained)), squeeze=False)
figure.suptitle('Smoke test: random weights; curves are not quality evidence' if QUICK_MODE else 'Training and validation history', y=1.002)
for row_index, (name, result) in enumerate(trained.items()):
    history = result['history']
    for axis, key, title in ((axes[row_index, 0], 'loss', f'{name} loss'), (axes[row_index, 1], 'accuracy', f'{name} accuracy')):
        train_values = history.get(key, [])
        val_values = history.get('val_' + key, [])
        if train_values:
            epochs = np.arange(1, len(train_values) + 1)
            axis.plot(epochs, train_values, marker='o', label='train')
            if val_values:
                axis.plot(np.arange(1, len(val_values) + 1), val_values, marker='o', label='validation')
            axis.set_xticks(epochs)
            axis.legend()
        else:
            axis.text(0.5, 0.5, 'No epoch history recorded', ha='center', va='center', transform=axis.transAxes)
        axis.set_title(title)
        axis.set_xlabel('Epoch')
        axis.grid(alpha=0.2)
figure.tight_layout()
figure.savefig(OUTPUT_DIR / 'training_curves.png', dpi=160, bbox_inches='tight')
plt.show()

def compact_plot_label(raw_label):
    crop_raw = raw_label.split('___', 1)[0]
    if '___' not in raw_label and '__' in raw_label:
        crop_raw = raw_label.split('__', 1)[0]
    elif '___' not in raw_label and '__' not in raw_label and '_' in raw_label:
        crop_raw = raw_label.split('_', 1)[0]
    crop_key = ' '.join(crop_raw.replace('__', ' ').replace('_', ' ').lower().split())
    crop = {'pepper bell': 'Bell pepper', 'pepper': 'Pepper', 'tomato': 'Tomato', 'potato': 'Potato'}.get(crop_key, crop_key.title())
    if '___' in raw_label:
        condition = raw_label.split('___', 1)[1]
    elif '__' in raw_label:
        condition = raw_label.split('__', 1)[1]
    elif '_' in raw_label:
        condition = raw_label.split('_', 1)[1]
    else:
        condition = 'Healthy'
    condition = ' '.join(condition.replace('__', ' ').replace('_', ' ').split())
    if condition.lower().startswith(crop.lower() + ' '):
        condition = condition[len(crop):].strip()
    if condition.lower() == 'bell healthy':
        condition = 'Healthy'
    elif condition.lower().startswith('bell '):
        condition = condition[5:]
    return f'{crop}: {condition}'

display_labels = [compact_plot_label(label) for label in class_names]
for name, result in trained.items():
    matrix = confusion_matrix(labels[test_idx], result['pred'])
    figure, axis = plt.subplots(figsize=(max(9, len(class_names) * 0.62), max(7, len(class_names) * 0.55)))
    image = axis.imshow(matrix, cmap='Blues')
    axis.set_xticks(range(len(class_names)), display_labels, rotation=75, ha='right', fontsize=8)
    axis.set_yticks(range(len(class_names)), display_labels, fontsize=8)
    axis.set(xlabel='Predicted class', ylabel='Actual class', title=f'{name} confusion matrix')
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f'confusion_matrix_{name}.png', dpi=160)
    plt.show()

# ---- notebook code cell 24 ----
best = trained[best_name]
truth = labels[test_idx]
for name, result in trained.items():
    report = classification_report(
        truth, result['pred'], target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(OUTPUT_DIR / f'per_class_report_{name}.csv')
best_report = pd.DataFrame(classification_report(
    truth, best['pred'], target_names=class_names, output_dict=True, zero_division=0
)).T
display(best_report)
print('Best model selected by macro F1:', best_name)

# ---- notebook code cell 26 ----
def gradcam(model, batch):
    feature_layer = next(
        (layer for layer in model.layers
         if isinstance(layer, tf.keras.Model) and layer.name != 'augmentation'),
        None,
    )
    if feature_layer is None:
        feature_layer = next(
            (layer for layer in reversed(model.layers)
             if isinstance(layer, tf.keras.layers.Conv2D)),
            None,
        )
    if feature_layer is None:
        return None

    # Rebuild the forward path in two pieces. This works for nested application
    # backbones on Keras 3, where a single multi-output Functional probe can be
    # disconnected after loading a .keras file.
    layer_index = model.layers.index(feature_layer)
    inbound = feature_layer._inbound_nodes[0].input_tensors
    layer_input = inbound[0] if isinstance(inbound, (list, tuple)) else inbound
    prefix_model = tf.keras.Model(model.input, layer_input)
    with tf.GradientTape() as tape:
        values = prefix_model(batch, training=False)
        feature_map = feature_layer(values, training=False)
        predictions = feature_map
        for layer in model.layers[layer_index + 1:]:
            try:
                predictions = layer(predictions, training=False)
            except TypeError:
                predictions = layer(predictions)
        target_index = tf.argmax(predictions[0])
        score = predictions[:, target_index]
    gradients = tape.gradient(score, feature_map)
    if gradients is None:
        return None
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(feature_map[0] * channel_weights, axis=-1), 0)
    return heatmap / (tf.reduce_max(heatmap) + 1e-8)

correct_indices = np.flatnonzero(best['pred'] == labels[test_idx])[:3]
incorrect_indices = np.flatnonzero(best['pred'] != labels[test_idx])[:3]
selected = [(int(test_idx[index]), True) for index in correct_indices]
selected += [(int(test_idx[index]), False) for index in incorrect_indices]
if not selected:
    print('No held-out examples were available for Grad-CAM.')
for image_index, _ in selected:
    image, _ = load_item(tf.constant(paths[image_index]), tf.constant(labels[image_index]))
    batch = image[None, ...]
    scores = best_model(batch, training=False).numpy()[0]
    predicted_index = int(scores.argmax())
    heat = gradcam(best_model, batch)
    if heat is None:
        print(f'Grad-CAM unavailable for {best_name}.')
        continue
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].imshow(image.numpy().astype('uint8'))
    axes[0].axis('off')
    axes[0].set_title('Input leaf')
    axes[1].imshow(image.numpy().astype('uint8'))
    resized_heat = tf.image.resize(heat[..., None], IMAGE_SIZE)[..., 0]
    axes[1].imshow(resized_heat, cmap='turbo', alpha=0.42)
    axes[1].axis('off')
    correctness = 'Correct' if predicted_index == labels[image_index] else 'Incorrect'
    axes[1].set_title(
        f'True: {class_names[int(labels[image_index])]}\n{correctness} prediction: {class_names[predicted_index]} ({scores[predicted_index]:.1%})'
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f'gradcam_{image_index}.png', dpi=150)
    plt.show()

# ---- notebook code cell 28 ----
summary_lines = [
    '# Model results summary', '',
    f'Dataset: `{DATA_DIR}`',
    f'Supported files in the selected one-copy tree: {candidate_file_count:,}',
    f'Images decoded and duplicate-checked in this run: {len(full_records):,}',
    f'Images in this training run: {len(paths):,}',
    f'Classes: {len(class_names)}',
    f'Best model by macro F1: {best_name}',
    f'The >90% accuracy target was {"met" if float(metrics.iloc[0]["accuracy"]) >= 0.90 else "not met"} on this held-out split.', '',
    '## Model comparison', '', metrics.to_markdown(index=False), '',
    '## Data insight', '',
    f'Full class counts range from {int(full_counts.min())} to {int(full_counts.max())}. '
    'Review macro F1, per-class recall, and each confusion matrix because class counts are uneven. '
    'Results describe one PlantVillage copy and may not transfer to field photos. '
    'Grad-CAM highlights influential regions and does not verify correctness.',
]
summary = '\n'.join(summary_lines)
(OUTPUT_DIR / 'results_summary.md').write_text(summary, encoding='utf-8')
print(summary)
print('Models:', ', '.join(MODEL_NAMES))
print('Saved models, class mapping, preprocessing metadata, metrics, plots, per-class reports, Grad-CAM images, and summary.')

# ---- notebook code cell 30 ----
model = tf.keras.models.load_model(MODEL_DIR / 'best_model.keras', compile=False)
saved_class_names = json.loads((MODEL_DIR / 'class_names.json').read_text(encoding='utf-8'))

def predict_image(file_path):
    image = tf.keras.utils.load_img(file_path, target_size=IMAGE_SIZE, color_mode='rgb')
    batch = tf.keras.utils.img_to_array(image, dtype='float32')[None, ...]
    probabilities = model(batch, training=False).numpy()[0]
    order = np.argsort(probabilities)[::-1][:3]
    return [(saved_class_names[index], float(probabilities[index])) for index in order]

print(predict_image(paths[test_idx[0]]))

# ---- notebook code cell 33 ----
required_artifacts = [MODEL_DIR / 'best_model.keras', MODEL_DIR / 'class_names.json', MODEL_DIR / 'model_metadata.json', OUTPUT_DIR / 'model_comparison.csv']
artifact_status = {str(p.relative_to(PROJECT_DIR)): p.is_file() for p in required_artifacts}
print(json.dumps(artifact_status, indent=2))
