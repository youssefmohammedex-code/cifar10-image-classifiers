# CIFAR-10 image classifiers: from k-NN to a CNN

[![tests](https://github.com/youssefmohammedex-code/cifar10-image-classifiers/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefmohammedex-code/cifar10-image-classifiers/actions/workflows/tests.yml)

Three ways to recognize what is in a photo, compared on the same data: **k-nearest neighbors written from scratch in NumPy**, a fully connected network (**MLP**) and a convolutional network (**CNN**), both in PyTorch. The CNN gets **91.5%** of the 10,000 CIFAR-10 test images right, and 19 of 22 photos from the internet.

![The CNN's answer and score for 24 internet photos: 19 of 22 are right, all three dogs are wrong, and two pictures show none of the 10 classes](docs/internet_cnn.png)

*The CNN on photos it was never trained on, shown as the square crop it sees before shrinking to 32×32 pixels. Green is right, red is wrong. The last two show none of the 10 classes, but the model has to pick one. [Photo credits](custom_images/CREDITS.md).*

**[Try it on your own photo in your browser](https://youssefmohammedex-code.github.io/cifar10-image-classifiers/)**: move and zoom the photo, and watch its answer change. The photo stays on your device.

## Results

| Model | Test accuracy (10,000 images) | Internet photos (22) | Parameters | Training time |
|---|---|---|---|---|
| k-NN (k = 3, all 45,000 training images) | 35.0% | 5 | none: it stores the images (527 MB) | none |
| MLP | 58.7% | 12 | 3.68M | 8.0 min |
| **CNN** | **91.5%** | **19** | **1.15M** | 3.4 min on a Colab GPU |

- **The CNN wins with a third of the MLP's parameters.** The MLP sees a flat list of 3,072 numbers. The CNN looks for small patterns anywhere in the image, which suits photos much better.
- **k-NN compares colors more than objects.** Photos with similar backgrounds are "near" each other, whatever is in them.
- **No tuning on the test set:** k was chosen by 5-fold cross-validation on training images, and the networks' weights by accuracy on 5,000 validation images.

## Where the CNN goes wrong

It gets 852 of the 10,000 test images wrong ([analyze_errors.py](analyze_errors.py), numbers in [docs/cnn_errors.json](docs/cnn_errors.json)).

<img src="docs/confusion_cnn.png" alt="Confusion matrix of the CNN: cat is the weakest class at 81%, most often mistaken for dog" width="520">

- **Cats and dogs are the main problem:** 138 errors, more than twice any other pair. Cat is the weakest class (81%) and automobile the strongest (96%).
- **Near misses are common:** the right class is among its top 2 answers 97.3% of the time.
- **Its score is a useful warning.** It averages 0.96 when it's right and 0.72 when it's wrong, so unsure answers can be set aside:

| Only accept answers scoring at least | Images answered | Accuracy on those |
|---|---|---|
| any score | 100% | 91.5% |
| 0.7 | 92.1% | 95.2% |
| 0.9 | 83.6% | 97.5% |
| 0.99 | 66.9% | 99.4% |

- **The same holds on the internet photos.** All three wrong answers and both pictures with no right answer score below 0.7, but so do two right answers (the cartoon cat and the painted horse). With only 24 photos, that's a hint, not proof.

These are the wrong answers it was most sure about:

![The CNN's 16 most confident mistakes on the test set](docs/mistakes_cnn.png)

**Not all of them are the model's fault.** The first is a green frog that CIFAR-10 labels "cat". Others are hard at 32×32 pixels even for a person: a seaplane on the water, or a sailing boat against the sky.

## Try it on your own photo

The quickest way is [the demo page](https://youssefmohammedex-code.github.io/cifar10-image-classifiers/). It runs the CNN in the browser, in plain JavaScript ([web/network.js](web/network.js)), with the weights stored in 8 bits: 1.1 MB instead of 4.4, and still 91.5% on the test images.

Or in Python:

```
pip install -r requirements.txt
python predict.py photo.jpg
```

```text
cat_03_cartoon.jpg: cat 66.1%, bird 20.5%, dog 7.2%
```

The trained weights are in the repository, so there is nothing to train or download. The 10 classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

## How it works

- **One preprocessing path** ([src/preprocess.py](src/preprocess.py)) for dataset images and photos: center square crop, resize to 32×32, then normalize with the training images' mean and standard deviation.
- **k-NN** ([src/knn.py](src/knn.py)): the whole distance matrix comes from one matrix product, which was 131 to 249 times faster than versions with Python loops. Tied votes go to the class of the nearest neighbor.
- **Loss functions** ([src/losses.py](src/losses.py)): multiclass SVM and softmax cross-entropy from scratch, checked against PyTorch.
- **CNN** ([src/models.py](src/models.py)): three blocks of two 3×3 convolutions with batch normalization, max pooling and dropout, then global average pooling and one linear layer.
- **Training** ([src/train.py](src/train.py)): 30 epochs of SGD with a one-cycle learning rate, random crops and horizontal flips, keeping the weights with the best validation accuracy.

The full write-up is in [report/report.pdf](report/report.pdf), and [demo.ipynb](demo.ipynb) runs every step with its outputs saved.

## Limits

- **It always answers with one of the 10 classes,** even for a portrait (cat, 66%) or a skyline (frog, 59%).
- **It works on 32×32 images,** so small objects and fine detail are lost.
- **22 internet photos are a small sample,** and some were picked to be hard: a cartoon, two paintings and a distant horse.

## Reproduce

```
python analyze_errors.py          # figures and numbers above (downloads CIFAR-10, ~170 MB, once)
python report/build_assets.py     # every figure, table and number in the report
jupyter notebook demo.ipynb       # the whole pipeline
```

To retrain the CNN on a free Colab GPU:

1. Upload this folder (without `data/`) to Google Drive as `MyDrive/deep learning assignment 2`.
2. Open `demo.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
3. Set `RETRAIN = True` in the Phase 4 configuration cell, then **Runtime → Run all**. The weights are saved to `checkpoints/cnn.pt` on Drive.

To rebuild the report's PDF, run `tectonic report.tex` (or `pdflatex report.tex` twice) in `report/`.

## Tests

```
pip install pytest
python -m pytest -q tests
```

19 tests, run on every push without downloading the dataset. They check k-NN against plain loops, the losses against PyTorch, image loading (phone photos stored sideways too), the data split, the command line, and that the saved CNN still gets 19 of the 22 photos right.

The demo page has its own tests ([web/test_page.py](web/test_page.py)). They use it like a visitor, in the engines of Chrome, Firefox and Safari, and compare its answers with Python's.

## Project layout

```text
predict.py           classify your own photos
analyze_errors.py    error analysis and the figures above
demo.ipynb           the whole pipeline, with saved outputs
src/                 preprocessing, k-NN, losses, models, training, plots
checkpoints/         trained weights and normalization statistics
custom_images/       24 internet photos, with credits
report/              the report and the script that builds its figures
tests/               pytest suite
web/                 the demo page, its build script and its tests
```

Built by Youssef Mohammad Elsayed for the Deep Learning course (CSE485/CSE488) at Ain Shams University.
