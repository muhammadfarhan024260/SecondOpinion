# Second Opinion: Alzheimer MRI classification

CSC 411 Artificial Intelligence, Bahria University Karachi Campus, Fall 2026.
**Student project. Not a medical device and not for medical use.**

Three models, written from scratch in PyTorch, sort a brain MRI slice into Non, Very Mild,
Mild or Moderate Demented.

| Number | Model | Parameters |
|---|---|---|
| 0 | ResNet baseline | 7.0 M |
| 1 | ConvNeXt V2 (Assignment 2 and CEP Model 1) | 3.4 M |
| 2 | Hybrid: ResNet blocks, then ConvNeXt V2 blocks (CEP Model 2) | 3.5 M |

## Run
    pip install -r requirements.txt
    python app/server.py          # http://127.0.0.1:8000, or double-click start.bat

The app needs trained models in `results/seed0/`.

## Train
Run `Alzheimer_Colab_Run.ipynb` on a Colab T4 GPU, or locally:

    python alzheimer.py prepare --zip archive.zip
    python alzheimer.py train --model 1 --seed 0

## Files
| Path | What it is |
|---|---|
| `alzheimer.py` | Data preparation, models, training, evaluation, prediction |
| `app/server.py` | Local web server, heatmaps, results summary |
| `app/landing.html`, `app/index.html` | Landing page and app |
| `results/seed*/` | Trained weights, metrics and charts for each run |

## Data and method
Original images only (6,400). Stratified 70/15/15 split by image with a fixed seed, duplicate and
overlap checks, normalisation from training images, square-root class-weighted sampling and light
augmentation on training batches only. 60 epochs of AdamW with warm-up and cosine decay; the
checkpoint with the best validation macro F1 is kept.

## Limits
The split is by image, so one person's slices may be in training and testing, which can raise the
scores. Moderate Demented is very small. Nothing has been checked on other hospitals' scans.

## Sources
Dataset: https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset (GNU LGPL).
ConvNeXt V2: https://arxiv.org/abs/2301.00808. ResNet: https://arxiv.org/abs/1512.03385.
