"""Tests that need no dataset download: they use random data and the committed weights."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze_errors as A
import predict
from src import data as D, inference as I, models as M, preprocess as pp
from src.knn import KNearestNeighbor
from src.losses import cross_entropy_loss, softmax, svm_loss


@pytest.fixture(scope="module")
def cnn():
    return predict.load_model("cnn")


# ------------------------------------------------------------------ k-NN
def test_knn_distances_match_plain_loops():
    rng = np.random.default_rng(0)
    train, test = rng.normal(size=(30, 12)), rng.normal(size=(7, 12))
    clf = KNearestNeighbor().train(train, np.zeros(30))
    loops = [[np.linalg.norm(a - b) for b in train] for a in test]
    np.testing.assert_allclose(clf.compute_distances(test), loops, rtol=1e-4)


def test_knn_identical_points_have_no_nan_distance():
    X = np.full((3, 3072), 0.1234, dtype=np.float32)
    d = KNearestNeighbor().train(X, [0, 1, 2]).compute_distances(X)
    assert np.isfinite(d).all()


def test_knn_tie_goes_to_the_nearest_neighbor():
    clf = KNearestNeighbor().train([[1.0], [2.0], [9.0]], [7, 3, 3])
    assert clf.predict([[0.0]], k=2)[0] == 7
    assert clf.predict([[0.0]], k=2, tie_break="lowest_label")[0] == 3
    assert clf.predict([[0.0]], k=3)[0] == 3          # a majority still wins


# ---------------------------------------------------------------- losses
def test_losses_match_pytorch():
    rng = np.random.default_rng(1)
    s, y = rng.normal(scale=5, size=(50, 10)), rng.integers(0, 10, 50)
    ts, ty = torch.from_numpy(s), torch.from_numpy(y)
    assert cross_entropy_loss(s, y) == pytest.approx(
        torch.nn.functional.cross_entropy(ts, ty).item())
    # PyTorch divides the hinge loss by the number of classes
    assert svm_loss(s, y) == pytest.approx(
        10 * torch.nn.functional.multi_margin_loss(ts, ty).item())


def test_softmax_survives_huge_scores():
    p = softmax([[1000.0, 0.0, -1000.0]])
    np.testing.assert_allclose(p, [[1.0, 0.0, 0.0]], atol=1e-12)


# --------------------------------------------------------- data and images
def test_split_is_balanced_disjoint_and_repeatable():
    y = np.repeat(np.arange(10), 100)
    X = np.arange(1000)
    Xtr, ytr, Xval, yval = D.train_val_split(X, y, num_val=200)
    assert not set(Xtr) & set(Xval) and len(Xtr) + len(Xval) == 1000
    assert (np.bincount(yval) == 20).all()
    np.testing.assert_array_equal(Xval, D.train_val_split(X, y, num_val=200)[2])


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "P"])
def test_any_image_mode_becomes_32x32_rgb(tmp_path, mode):
    path = tmp_path / "x.png"
    Image.new(mode, (90, 40)).save(path)
    x = pp.load_image(path)
    assert x.shape == (32, 32, 3) and x.dtype == np.uint8


def test_sideways_phone_photo_is_turned_upright(tmp_path):
    upright = np.zeros((60, 60, 3), dtype=np.uint8)
    upright[:30] = 255                                 # white on top
    stored = Image.fromarray(np.rot90(upright))        # turned left, as a phone may store it
    exif = stored.getexif()
    exif[274] = 6                                      # "turn right to view"
    stored.save(tmp_path / "phone.png", exif=exif)
    x = pp.load_image(tmp_path / "phone.png")
    assert x[:14].mean() > 250 and x[18:].mean() < 5


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("name,millions", [("mlp", 3.68), ("cnn", 1.15)])
def test_model_size_and_output_shape(name, millions):
    model = M.build_model(name).eval()
    assert M.count_parameters(model) / 1e6 == pytest.approx(millions, abs=0.01)
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_saved_cnn_gets_19_of_22_internet_photos(cnn):
    web = I.load_folder(ROOT / "custom_images", D.CLASSES)
    pred = predict.classify(web.paths, cnn).argmax(1)
    known = web.labels >= 0
    assert known.sum() == 22
    assert (pred[known] == web.labels[known]).sum() == 19


# --------------------------------------------------------- command line
def test_predict_command(capsys):
    predict.main([str(ROOT / "custom_images" / "airplane_01.jpg"), "--top", "1"])
    out = capsys.readouterr().out
    assert out.startswith("airplane_01.jpg: airplane ") and out.count("%") == 1


def test_predict_command_expands_wildcards(capsys):
    predict.main([str(ROOT / "custom_images" / "ship_*.jpg")])
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_predict_command_reports_bad_files(tmp_path, capsys):
    (tmp_path / "notes.jpg").write_text("not an image")
    for path, message in [("missing.jpg", "no such file"), (tmp_path / "notes.jpg", "not an image")]:
        with pytest.raises(SystemExit):
            predict.main([str(path)])
        assert message in capsys.readouterr().err


# -------------------------------------------------------- error analysis
def test_confused_pairs_add_both_directions():
    cm = A.confusion([0, 0, 1, 1, 2], [0, 1, 0, 0, 2], 3)
    top = A.confused_pairs(cm, ["a", "b", "c"], top=1)[0]
    assert top == {"pair": ["a", "b"], "errors": 3, "a_as_b": 1, "b_as_a": 2}


def test_accuracy_by_threshold():
    rows = A.accuracy_by_threshold(np.array([0.9, 0.8, 0.4, 0.3]),
                                   np.array([True, True, False, True]), (0.0, 0.5, 0.99))
    assert [r["answered"] for r in rows] == [1.0, 0.5, 0.0]
    assert [r["accuracy"] for r in rows] == [0.75, 1.0, None]
