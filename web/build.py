"""Build the demo page into site/: the trained CNN as a small file, the 24 internet photos and the page itself.

    npm ci --prefix web --ignore-scripts      # the font
    python web/build.py
    python -m http.server -d site             # then open http://localhost:8000

The page runs the CNN in the visitor's browser (web/network.js), so there is no server and no photo is uploaded.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from predict import load_model  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.data import CLASSES, STATS_PATH  # noqa: E402
from src.inference import parse_label  # noqa: E402

WEB, SITE, PHOTOS = ROOT / "web", ROOT / "site", ROOT / "custom_images"
PAGE = ("index.html", "style.css", "page.js", "worker.js", "network.js", "shared.png")
FONT = WEB / "node_modules" / "@fontsource-variable" / "familjen-grotesk"


def fold(model) -> list[tuple[np.ndarray, np.ndarray]]:
    """The six convolutions as (weights, bias), with each batch normalization folded into the one before it."""
    layers = [m for m in model.features.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.BatchNorm2d))]
    folded = []
    for conv, norm in zip(layers[::2], layers[1::2], strict=True):
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        folded.append(((conv.weight * scale[:, None, None, None]).detach().numpy(),
                       (norm.bias - norm.running_mean * scale).detach().numpy()))
    return folded


def shrink(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """8-bit whole numbers and one scale per filter: a quarter of the size."""
    scale = np.abs(weights).max(axis=(1, 2, 3)) / 127
    return np.round(weights / scale[:, None, None, None]).astype(np.int8), scale.astype(np.float32)


def export(model) -> tuple[bytes, list[list[int]]]:
    """model.bin: every scale and bias, the last layer, then the 8-bit weights. Little-endian, in network order."""
    convs = [(*shrink(w), b) for w, b in fold(model)]
    last = model.head[-1]
    floats = [part for _, scale, bias in convs for part in (scale, bias)]
    floats += [last.weight.detach().numpy().ravel(), last.bias.detach().numpy()]
    data = np.concatenate(floats).astype("<f4").tobytes() + b"".join(w.tobytes() for w, _, _ in convs)
    return data, [[w.shape[1], w.shape[0]] for w, _, _ in convs]


def credits() -> dict[str, dict]:
    """File name -> title, link, author and license, from custom_images/CREDITS.md."""
    row = re.compile(r"^\| (\S+\.jpg) \| \[(.+)\]\((https://\S+)\) \| (.+) \| (.+) \|$", re.M)
    text = (PHOTOS / "CREDITS.md").read_text(encoding="utf-8")
    return {name: {"title": title.rsplit(".", 1)[0], "link": link, "author": author, "license": license}
            for name, title, link, author, license in row.findall(text)}


def facts() -> dict:
    """The numbers the page quotes, from the error analysis (analyze_errors.py)."""
    errors = json.loads((ROOT / "docs" / "cnn_errors.json").read_text(encoding="utf-8"))
    sure = next(row for row in errors["accuracy_by_min_score"] if row["min_score"] == 0.7)
    unsure = (errors["accuracy"] - sure["answered"] * sure["accuracy"]) / (1 - sure["answered"])
    return {"accuracy": errors["accuracy"], "sure": sure["accuracy"], "unsure": unsure,
            "right": errors["internet_right"], "known": errors["internet_labeled"]}


def main() -> None:
    if not FONT.exists():
        sys.exit("Get the font first: npm ci --prefix web --ignore-scripts")
    shutil.rmtree(SITE, ignore_errors=True)
    (SITE / "photos").mkdir(parents=True)
    data, layers = export(load_model("cnn"))
    (SITE / "model.bin").write_bytes(data)

    source, photos = credits(), []
    for path in sorted(PHOTOS.glob("*.jpg")):
        shutil.copy(path, SITE / "photos" / path.name)
        with Image.open(path) as image:
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            small = image.convert("RGB").resize((240, 240), Image.Resampling.LANCZOS, (left, top, left + side, top + side))
        small.save(SITE / "photos" / f"small_{path.name}", quality=78, optimize=True)
        photos.append({"file": path.name, "label": parse_label(path.name, CLASSES), **source[path.name]})
    stats = pp.load_norm_stats(STATS_PATH)
    info = {"classes": list(CLASSES), "mean": stats["mean"].tolist(), "std": stats["std"].tolist(), "layers": layers,
            "facts": facts(), "photos": photos}
    (SITE / "info.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

    for name in PAGE:
        shutil.copy(WEB / name, SITE / name)
    shutil.copy(FONT / "files" / "familjen-grotesk-latin-wght-normal.woff2", SITE / "familjen.woff2")
    shutil.copy(FONT / "LICENSE", SITE / "familjen-LICENSE.txt")
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    print(f"{SITE}: {size / 1024:,.0f} KB, of which the model {len(data) / 1024:,.0f} KB")


if __name__ == "__main__":
    main()
