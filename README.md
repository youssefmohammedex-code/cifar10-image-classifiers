# CSE485/CSE488 Deep Learning — Assignment 2: Image Classifiers (CIFAR-10)

Youssef Mohammad Elsayed

| Path | Contents |
|---|---|
| `src/preprocess.py` | The single preprocessing pipeline (dataset + internet images) |
| `src/data.py` | CIFAR-10 loading, stratified train/val split, k-NN and PyTorch views |
| `src/knn.py` | k-NN from scratch: vectorized L2 distances, voting, cross-validation |
| `src/losses.py` | Multiclass SVM hinge loss and softmax cross-entropy (forward only) |
| `src/models.py` | MLP and CNN (PyTorch) |
| `src/train.py` | Training loop, evaluation, checkpoints |
| `src/inference.py` | Running every model on images from disk (Phase 5) |
| `src/utils.py` | Seeding and plots |
| `demo.ipynb` | End-to-end reproducible pipeline, with saved outputs |
| `checkpoints/` | Normalization stats and trained weights (`mlp.pt`, `cnn.pt`) |
| `custom_images/` | 24 images from Wikimedia Commons (Phase 5); credits in `CREDITS.md` |
| `report/report.pdf` | The report |
| `report/report.tex`, `report/build_assets.py` | Report source, and the script that generates its figures, tables and numbers |

## Results

| Model | CIFAR-10 test accuracy | Internet images (22 labeled) |
|---|---|---|
| k-NN (k = 3, 45,000 training images) | 35.0% | 5 / 22 |
| MLP | 58.7% | 12 / 22 |
| CNN | 91.5% | 19 / 22 |

## Run locally

```
pip install -r requirements.txt
jupyter notebook demo.ipynb
```

CIFAR-10 (~170 MB) is downloaded to `data/` on first run. The notebook loads
the trained weights from `checkpoints/` if present; without them and without a
GPU it only does a short training run to check the pipeline.

## Train the CNN on Google Colab

1. Upload this folder (without `data/`) to Google Drive as
   `MyDrive/deep learning assignment 2`.
2. Open `demo.ipynb` from Drive in Colab and select
   **Runtime → Change runtime type → T4 GPU**.
3. Set `RETRAIN = True` in the Phase 4 configuration cell (otherwise the
   saved `cnn.pt` is loaded), then **Runtime → Run all**. The first cell
   mounts Drive. Trained weights are written to `checkpoints/cnn.pt` on Drive
   (30 epochs took 3.4 min on a Colab GPU).

## Rebuild the report

```
python report/build_assets.py
cd report
tectonic report.tex        # or: pdflatex report.tex (twice)
```

`build_assets.py` regenerates every figure, table and number in the report
from the code and the trained weights; `report.tex` reads them from
`report/generated/` and `report/figures/`.
