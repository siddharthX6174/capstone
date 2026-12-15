# Food Classification with Deep Learning in Keras

See [Food Classification with Deep Learning in Keras.md](Food%20Classification%20with%20Deep%20Learning%20in%20Keras.md) for the original experiment writeup and results.

## Quick Start

### 1. Python Training, Evaluation & Inference

Install dependencies (Python 3.10–3.12 recommended for TensorFlow):

```bash
pip install -r requirements.txt
```

Run offline pipeline sanity checks (no dataset required):

```bash
python food.py check
pytest tests/test_pipeline.py
```

Download and extract the [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) so `food-101/images` and `food-101/meta` exist, then train:

```bash
python food.py train --data-dir food-101 --output-dir checkpoints
```

Evaluate on the held-out test set (optionally with 10-crop averaging):

```bash
python food.py evaluate --model checkpoints/best_model.keras --data-dir food-101 --ten-crop
```

Classify a single image:

```bash
python food.py predict --model checkpoints/best_model.keras --image path/to/food.jpg
```

### 2. Web Demo (`food-101-webapp`)

The browser demo uses the pre-exported `InceptionV3` Food-101 model (`model4b.10-0.68_weights.buf`) locally—no external S3 bucket or CORS proxy required:

```bash
cd food-101-webapp
npm install
npm test
npm run dev
```
