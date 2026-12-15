"""Food-101 classification training, evaluation, and inference pipeline.

Modernized for TensorFlow / tf.keras (Keras 2/3) with streaming tf.data input,
proper InceptionV3 [-1, 1] preprocessing, stratified train/val/test separation,
cross-platform paths, and CLI subcommands (train, evaluate, predict, check).
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

FOOD101_CLASSES: List[str] = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder",
    "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes",
    "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice",
    "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich",
    "grilled_salmon", "guacamole", "gyoza", "hamburger", "hot_and_sour_soup",
    "hot_dog", "huevos_rancheros", "hummus", "ice_cream", "lasagna",
    "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons", "miso_soup",
    "mussels", "nachos", "omelette", "onion_rings", "oysters",
    "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck",
    "pho", "pizza", "pork_chop", "poutine", "prime_rib",
    "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake", "risotto",
    "samosa", "sashimi", "scallops", "seaweed_salad", "shrimp_and_grits",
    "spaghetti_bolognese", "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake",
    "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare",
    "waffles",
]


def _import_tf():
    """Import TensorFlow lazily so pure-NumPy helpers and tests work without TF."""
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for model training, evaluation, and inference. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc


def load_classes(classes_path: Optional[str] = None) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Load class names from classes.txt or fall back to canonical Food-101 classes."""
    if classes_path and os.path.isfile(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
    else:
        classes = list(FOOD101_CLASSES)
    class_to_ix = {name: idx for idx, name in enumerate(classes)}
    ix_to_class = {idx: name for idx, name in enumerate(classes)}
    return classes, class_to_ix, ix_to_class


def parse_split_file(
    split_path: str,
    images_dir: str,
    class_to_ix: Dict[str, int],
) -> Tuple[List[str], List[int]]:
    """Parse a Food-101 meta split file (e.g. train.txt or test.txt) into filepaths and labels."""
    if not os.path.isfile(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")

    filepaths: List[str] = []
    labels: List[int] = []
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            parts = entry.replace("\\", "/").split("/")
            if len(parts) != 2:
                raise ValueError(f"Unexpected split entry '{entry}' in {split_path}")
            class_name, image_id = parts
            if class_name not in class_to_ix:
                raise KeyError(f"Unknown class '{class_name}' in {split_path}")
            img_path = os.path.join(images_dir, class_name, f"{image_id}.jpg")
            filepaths.append(img_path)
            labels.append(class_to_ix[class_name])
    return filepaths, labels


def preprocess_inception(x: np.ndarray) -> np.ndarray:
    """Scale [0, 255] RGB image(s) to [-1, 1] as expected by InceptionV3."""
    arr = np.asarray(x, dtype=np.float32).copy()
    arr /= 255.0
    arr -= 0.5
    arr *= 2.0
    return arr


def resize_min_side(img_array: np.ndarray, min_side: int = 299) -> np.ndarray:
    """Resize an HxWxC uint8/float image so its shorter edge is at least min_side."""
    if img_array.ndim != 3 or img_array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {img_array.shape}")
    h, w, _ = img_array.shape
    if h >= min_side and w >= min_side:
        return img_array

    scale = float(min_side) / float(min(h, w))
    new_h = max(min_side, int(round(h * scale)))
    new_w = max(min_side, int(round(w * scale)))

    try:
        from PIL import Image
        pil_img = Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))
        resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=img_array.dtype)
    except ImportError:
        from scipy.ndimage import zoom
        zoom_factors = (new_h / float(h), new_w / float(w), 1.0)
        return zoom(img_array, zoom_factors, order=1).astype(img_array.dtype)


def center_crop(img_array: np.ndarray, crop_size: int = 299) -> np.ndarray:
    """Extract an exact center crop of shape (crop_size, crop_size, 3)."""
    resized = resize_min_side(img_array, min_side=crop_size)
    h, w, _ = resized.shape
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    return resized[top:top + crop_size, left:left + crop_size, :]


def generate_10_crops(img_array: np.ndarray, crop_size: int = 299) -> np.ndarray:
    """Generate 10 deterministic crops (4 corners + center, original + horizontal flip)."""
    resized = resize_min_side(img_array, min_side=crop_size)
    h, w, _ = resized.shape
    flipped = np.fliplr(resized)

    def _five_crops(arr: np.ndarray) -> List[np.ndarray]:
        top = (h - crop_size) // 2
        left = (w - crop_size) // 2
        return [
            arr[:crop_size, :crop_size, :],
            arr[:crop_size, w - crop_size:, :],
            arr[h - crop_size:, :crop_size, :],
            arr[h - crop_size:, w - crop_size:, :],
            arr[top:top + crop_size, left:left + crop_size, :],
        ]

    crops = _five_crops(resized) + _five_crops(flipped)
    return np.stack(crops, axis=0)


def load_rgb_image(image_path: str) -> np.ndarray:
    """Load an image file from disk as an HxWx3 RGB uint8 NumPy array."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except ImportError:
        import matplotlib.image as mpimg
        arr = mpimg.imread(image_path)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return arr


def build_model(
    num_classes: int = 101,
    input_shape: Tuple[int, int, int] = (299, 299, 3),
    dropout_rate: float = 0.4,
    l2_reg: float = 0.0005,
    weights: Optional[str] = "imagenet",
):
    """Build the InceptionV3 Food-101 classifier using modern tf.keras APIs."""
    tf = _import_tf()
    keras = tf.keras
    layers = keras.layers

    base_model = keras.applications.InceptionV3(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    x = base_model.output
    x = layers.AveragePooling2D(pool_size=(8, 8))(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Flatten()(x)
    predictions = layers.Dense(
        num_classes,
        kernel_initializer="glorot_uniform",
        kernel_regularizer=keras.regularizers.l2(l2_reg),
        activation="softmax",
        name="dense_1",
    )(x)
    model = keras.Model(inputs=base_model.input, outputs=predictions)
    return model, base_model


def make_dataset(
    filepaths: Sequence[str],
    labels: Sequence[int],
    num_classes: int,
    batch_size: int = 32,
    training: bool = False,
    image_size: int = 299,
    seed: int = 42,
):
    """Create a streaming tf.data.Dataset with InceptionV3 [-1, 1] preprocessing."""
    tf = _import_tf()
    AUTOTUNE = tf.data.AUTOTUNE

    ds = tf.data.Dataset.from_tensor_slices((list(filepaths), list(labels)))
    if training:
        ds = ds.shuffle(buffer_size=min(len(filepaths), 10000), seed=seed, reshuffle_each_iteration=True)

    def _load_and_preprocess(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.cast(img, tf.float32)

        if training:
            # Resize slightly larger then randomly crop, matching 299x299 input
            shape = tf.shape(img)
            h, w = tf.cast(shape[0], tf.float32), tf.cast(shape[1], tf.float32)
            scale = tf.maximum(330.0 / tf.minimum(h, w), 1.0)
            new_h = tf.cast(tf.math.round(h * scale), tf.int32)
            new_w = tf.cast(tf.math.round(w * scale), tf.int32)
            img = tf.image.resize(img, [new_h, new_w])
            img = tf.image.random_crop(img, size=[image_size, image_size, 3])
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, max_delta=0.1)
        else:
            shape = tf.shape(img)
            h, w = tf.cast(shape[0], tf.float32), tf.cast(shape[1], tf.float32)
            scale = tf.maximum(float(image_size) / tf.minimum(h, w), 1.0)
            new_h = tf.cast(tf.math.round(h * scale), tf.int32)
            new_w = tf.cast(tf.math.round(w * scale), tf.int32)
            img = tf.image.resize(img, [new_h, new_w])
            img = tf.image.resize_with_crop_or_pad(img, image_size, image_size)

        img = tf.keras.applications.inception_v3.preprocess_input(img)
        one_hot = tf.one_hot(label, depth=num_classes)
        return img, one_hot

    ds = ds.map(_load_and_preprocess, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def train_model(
    data_dir: str,
    output_dir: str = "checkpoints",
    batch_size: int = 32,
    epochs_head: int = 5,
    epochs_finetune: int = 32,
    val_fraction: float = 0.15,
    unfreeze_from: int = 172,
    seed: int = 42,
):
    """Train Food-101 InceptionV3 in two stages with proper train/val/test separation."""
    tf = _import_tf()
    keras = tf.keras

    classes_path = os.path.join(data_dir, "meta", "classes.txt")
    train_split = os.path.join(data_dir, "meta", "train.txt")
    test_split = os.path.join(data_dir, "meta", "test.txt")
    images_dir = os.path.join(data_dir, "images")

    classes, class_to_ix, _ = load_classes(classes_path)
    num_classes = len(classes)

    train_files_all, train_labels_all = parse_split_file(train_split, images_dir, class_to_ix)
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_files_all,
        train_labels_all,
        test_size=val_fraction,
        stratify=train_labels_all,
        random_state=seed,
    )

    test_files: List[str] = []
    test_labels: List[int] = []
    if os.path.isfile(test_split):
        test_files, test_labels = parse_split_file(test_split, images_dir, class_to_ix)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Classes: {num_classes} | Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    train_ds = make_dataset(train_files, train_labels, num_classes, batch_size=batch_size, training=True, seed=seed)
    val_ds = make_dataset(val_files, val_labels, num_classes, batch_size=batch_size, training=False, seed=seed)

    model, base_model = build_model(num_classes=num_classes)

    if epochs_head > 0:
        print(f"Stage 1: Training classification head for {epochs_head} epochs...")
        for layer in base_model.layers:
            layer.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        head_ckpt = os.path.join(output_dir, "head_best.keras")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_head,
            callbacks=[
                keras.callbacks.ModelCheckpoint(head_ckpt, monitor="val_loss", save_best_only=True, verbose=1),
                keras.callbacks.CSVLogger(os.path.join(output_dir, "stage1_head.csv")),
            ],
        )

    if epochs_finetune > 0:
        print(f"Stage 2: Fine-tuning layers[{unfreeze_from}:] for {epochs_finetune} epochs...")
        for layer in model.layers[:unfreeze_from]:
            layer.trainable = False
        for layer in model.layers[unfreeze_from:]:
            layer.trainable = True

        def lr_schedule(epoch: int) -> float:
            if epoch < 15:
                return 0.01
            if epoch < 28:
                return 0.002
            return 0.0004

        model.compile(
            optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        best_ckpt = os.path.join(output_dir, "best_model.keras")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_finetune,
            callbacks=[
                keras.callbacks.LearningRateScheduler(lr_schedule),
                keras.callbacks.ModelCheckpoint(best_ckpt, monitor="val_loss", save_best_only=True, verbose=1),
                keras.callbacks.CSVLogger(os.path.join(output_dir, "stage2_finetune.csv")),
            ],
        )

    final_path = os.path.join(output_dir, "final_model.keras")
    model.save(final_path)
    print(f"Saved final model to {final_path}")

    if test_files:
        test_ds = make_dataset(test_files, test_labels, num_classes, batch_size=batch_size, training=False, seed=seed)
        test_loss, test_acc = model.evaluate(test_ds, verbose=1)
        print(f"Held-out Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    return model


def evaluate_model(
    model_path: str,
    data_dir: str,
    batch_size: int = 32,
    use_10_crop: bool = False,
    max_samples: Optional[int] = None,
) -> Tuple[float, float]:
    """Evaluate a saved Keras model on the held-out Food-101 test split."""
    tf = _import_tf()
    model = tf.keras.models.load_model(model_path)

    classes_path = os.path.join(data_dir, "meta", "classes.txt")
    test_split = os.path.join(data_dir, "meta", "test.txt")
    images_dir = os.path.join(data_dir, "images")
    classes, class_to_ix, _ = load_classes(classes_path)

    test_files, test_labels = parse_split_file(test_split, images_dir, class_to_ix)
    if max_samples is not None:
        test_files = test_files[:max_samples]
        test_labels = test_labels[:max_samples]

    if not use_10_crop:
        test_ds = make_dataset(test_files, test_labels, len(classes), batch_size=batch_size, training=False)
        loss, acc = model.evaluate(test_ds, verbose=1)
        print(f"Single-Crop Test Loss: {loss:.4f} | Top-1 Accuracy: {acc * 100:.2f}%")
        return float(acc), 0.0

    top1_hits = 0
    top5_hits = 0
    for idx, (path, label) in enumerate(zip(test_files, test_labels)):
        img = load_rgb_image(path)
        crops = preprocess_inception(generate_10_crops(img, crop_size=299))
        probs = model.predict(crops, verbose=0).mean(axis=0)
        top5 = np.argsort(probs)[-5:][::-1]
        if top5[0] == label:
            top1_hits += 1
        if label in top5:
            top5_hits += 1
        if (idx + 1) % 500 == 0:
            print(f"Evaluated {idx + 1}/{len(test_files)} images...")

    total = max(len(test_files), 1)
    top1 = top1_hits / total
    top5 = top5_hits / total
    print(f"10-Crop Top-1 Accuracy: {top1 * 100:.2f}% | Top-5 Accuracy: {top5 * 100:.2f}%")
    return top1, top5


def predict_image(
    model_path: str,
    image_path: str,
    classes_path: Optional[str] = None,
    top_k: int = 5,
    use_10_crop: bool = True,
) -> List[Tuple[str, float]]:
    """Predict top-K Food-101 classes for a single image file."""
    tf = _import_tf()
    _, _, ix_to_class = load_classes(classes_path)
    model = tf.keras.models.load_model(model_path)

    img = load_rgb_image(image_path)
    if use_10_crop:
        batch = preprocess_inception(generate_10_crops(img, crop_size=299))
        probs = model.predict(batch, verbose=0).mean(axis=0)
    else:
        crop = center_crop(img, crop_size=299)
        batch = preprocess_inception(np.expand_dims(crop, axis=0))
        probs = model.predict(batch, verbose=0)[0]

    top_indices = np.argsort(probs)[-top_k:][::-1]
    results = [(ix_to_class.get(int(i), str(i)), float(probs[i])) for i in top_indices]
    for rank, (name, prob) in enumerate(results, start=1):
        print(f"{rank}. {name.replace('_', ' ')}: {prob * 100:.2f}%")
    return results


def run_self_check() -> int:
    """Verify preprocessing, cropping, and class metadata offline without the dataset."""
    classes, class_to_ix, ix_to_class = load_classes()
    assert len(classes) == 101, f"Expected 101 classes, got {len(classes)}"
    assert len(class_to_ix) == 101 and len(ix_to_class) == 101

    sample = np.random.randint(0, 256, size=(220, 340, 3), dtype=np.uint8)
    crops = generate_10_crops(sample, crop_size=299)
    assert crops.shape == (10, 299, 299, 3), f"Unexpected 10-crop shape: {crops.shape}"

    scaled = preprocess_inception(crops)
    assert scaled.dtype == np.float32
    assert scaled.min() >= -1.0 and scaled.max() <= 1.0

    print("Offline checks passed: 101 classes, resize_min_side, 10-crop (10, 299, 299, 3), [-1, 1] scaling.")

    try:
        tf = _import_tf()
        print(f"TensorFlow {tf.__version__} detected; building InceptionV3 head (weights=None)...")
        model, _ = build_model(num_classes=len(classes), weights=None)
        dummy = np.zeros((1, 299, 299, 3), dtype=np.float32)
        out = model(dummy, training=False).numpy()
        assert out.shape == (1, 101), f"Unexpected output shape: {out.shape}"
        print(f"Model forward check passed: output shape {out.shape}, sum={out.sum():.6f}")
    except RuntimeError as exc:
        print(f"TensorFlow runtime check skipped: {exc}")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Food-101 Deep Learning Pipeline (Keras / TensorFlow)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train InceptionV3 on the Food-101 dataset")
    p_train.add_argument("--data-dir", default="food-101", help="Path to extracted food-101 directory")
    p_train.add_argument("--output-dir", default="checkpoints", help="Directory to save checkpoints and logs")
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--epochs-head", type=int, default=5)
    p_train.add_argument("--epochs-finetune", type=int, default=32)
    p_train.add_argument("--val-fraction", type=float, default=0.15)
    p_train.add_argument("--unfreeze-from", type=int, default=172)
    p_train.add_argument("--seed", type=int, default=42)

    p_eval = sub.add_parser("evaluate", help="Evaluate a trained model on food-101/meta/test.txt")
    p_eval.add_argument("--model", required=True, help="Path to saved .keras or .h5 model")
    p_eval.add_argument("--data-dir", default="food-101", help="Path to extracted food-101 directory")
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--ten-crop", action="store_true", help="Evaluate using 10-crop averaging")
    p_eval.add_argument("--max-samples", type=int, default=None)

    p_pred = sub.add_parser("predict", help="Classify a food image using a trained model")
    p_pred.add_argument("--model", required=True, help="Path to saved .keras or .h5 model")
    p_pred.add_argument("--image", required=True, help="Path to input image file")
    p_pred.add_argument("--classes", default=None, help="Optional path to classes.txt")
    p_pred.add_argument("--top-k", type=int, default=5)
    p_pred.add_argument("--single-crop", action="store_true", help="Use single center crop instead of 10-crop")

    sub.add_parser("check", help="Run offline pipeline sanity checks")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        train_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            epochs_head=args.epochs_head,
            epochs_finetune=args.epochs_finetune,
            val_fraction=args.val_fraction,
            unfreeze_from=args.unfreeze_from,
            seed=args.seed,
        )
        return 0
    if args.command == "evaluate":
        evaluate_model(
            model_path=args.model,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            use_10_crop=args.ten_crop,
            max_samples=args.max_samples,
        )
        return 0
    if args.command == "predict":
        predict_image(
            model_path=args.model,
            image_path=args.image,
            classes_path=args.classes,
            top_k=args.top_k,
            use_10_crop=not args.single_crop,
        )
        return 0
    if args.command == "check":
        return run_self_check()
    return 1


if __name__ == "__main__":
    sys.exit(main())
