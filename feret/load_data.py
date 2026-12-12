from pathlib import Path

import numpy as np
from PIL import Image


def load_feret_data(data_dir):
    base = Path(data_dir)
    splits = {"fa": ([], []), "fb": ([], [])}
    for path in sorted(base.rglob("*")):
        if path.suffix.lower() not in {".tif", ".tiff"} or not path.is_file():
            continue
        # Only exact directories below the dataset root identify a split.
        parts = {p.lower() for p in path.relative_to(base).parts[:-1]}
        matches = parts.intersection(splits)
        if not matches:
            continue
        if len(matches) > 1:
            raise ValueError(f"Ambiguous FERET split (fa and fb): {path}")
        images, labels = splits[matches.pop()]
        with Image.open(path) as source:
            image = source.convert("L").resize((60, 60))
            images.append(np.asarray(image).flatten())
        labels.append(path.stem.split("_")[0])

    return tuple((np.asarray(images), np.asarray(labels)) for images, labels in splits.values())
