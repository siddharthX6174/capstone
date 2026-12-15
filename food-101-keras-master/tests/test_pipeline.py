import os
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import food  # noqa: E402
import tools.image_gen_extended as ige  # noqa: E402


def test_food101_classes_integrity():
    classes, class_to_ix, ix_to_class = food.load_classes()
    assert len(classes) == 101
    assert len(set(classes)) == 101
    assert classes[0] == "apple_pie"
    assert classes[-1] == "waffles"
    assert class_to_ix["sushi"] == 95
    assert ix_to_class[95] == "sushi"


def test_parse_split_file_cross_platform(tmp_path):
    split_file = tmp_path / "train.txt"
    split_file.write_text("apple_pie/1005649\nsushi\\12345\n\n", encoding="utf-8")
    _, class_to_ix, _ = food.load_classes()

    paths, labels = food.parse_split_file(str(split_file), str(tmp_path / "images"), class_to_ix)
    assert len(paths) == 2
    assert paths[0] == os.path.join(str(tmp_path / "images"), "apple_pie", "1005649.jpg")
    assert paths[1] == os.path.join(str(tmp_path / "images"), "sushi", "12345.jpg")
    assert labels == [class_to_ix["apple_pie"], class_to_ix["sushi"]]


def test_preprocess_inception_range():
    arr = np.array([[[0, 127.5, 255]]], dtype=np.uint8)
    out = food.preprocess_inception(arr)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0, 0], -1.0, atol=1e-5)
    np.testing.assert_allclose(out[0, 0, 2], 1.0, atol=1e-5)


def test_resize_and_10_crops_on_small_image():
    small_img = np.random.randint(0, 256, size=(180, 240, 3), dtype=np.uint8)
    resized = food.resize_min_side(small_img, min_side=299)
    assert min(resized.shape[:2]) >= 299

    crops = food.generate_10_crops(small_img, crop_size=299)
    assert crops.shape == (10, 299, 299, 3)

    center = food.center_crop(small_img, crop_size=299)
    assert center.shape == (299, 299, 3)


def test_image_gen_extended_crops_and_preprocess():
    img = np.arange(320 * 340 * 3, dtype=np.float32).reshape(320, 340, 3)
    c_odd = ige.center_crop(img, (299, 299))
    assert c_odd.shape == (299, 299, 3)

    c_even = ige.center_crop(img, (300, 300))
    assert c_even.shape == (300, 300, 3)

    rng = np.random.RandomState(123)
    r = ige.random_crop(img, (299, 299), rng=rng)
    assert r.shape == (299, 299, 3)

    with pytest.raises(ValueError):
        ige.random_crop(np.zeros((100, 100, 3)), (299, 299), rng=rng)

    scaled = ige.preprocess_input(np.array([0.0, 255.0]))
    np.testing.assert_allclose(scaled, [-1.0, 1.0], atol=1e-5)


def test_numpy_array_iterator_without_pool_or_seed():
    X = np.random.randint(0, 256, size=(6, 320, 320, 3), dtype=np.uint8)
    y = np.eye(101, dtype=np.float32)[:6]

    gen = ige.ImageDataGenerator(horizontal_flip=True)
    gen.config["random_crop_size"] = (299, 299)
    gen.set_pipeline([ige.random_transform, ige.random_crop, ige.preprocess_input])

    it = gen.flow(X, y, batch_size=3, shuffle=True, seed=None, pool=None)
    batch_x, batch_y = next(it)
    assert batch_x.shape == (3, 299, 299, 3)
    assert batch_y.shape == (3, 101)
    assert batch_x.min() >= -1.0001 and batch_x.max() <= 1.0001


def test_food_cli_check_and_help():
    res_check = subprocess.run(
        [sys.executable, os.path.join(PROJECT_ROOT, "food.py"), "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_check.returncode == 0
    assert "Offline checks passed" in res_check.stdout

    res_help = subprocess.run(
        [sys.executable, os.path.join(PROJECT_ROOT, "food.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_help.returncode == 0
    assert "train" in res_help.stdout and "predict" in res_help.stdout
