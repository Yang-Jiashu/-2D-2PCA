from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


def load_data(data_dir):
    images = []
    labels = []
    # Stable input order makes the seeded split portable between filesystems.
    for person in sorted(Path(data_dir).iterdir()):
        if not person.is_dir():
            continue
        paths = sorted(p for p in person.iterdir() if p.suffix.lower() == ".pgm" and p.is_file())
        if len(paths) == 1:
            raise ValueError(f"ORL needs at least two PGM images per person: {person}")
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("L").resize((60, 60))
                images.append(np.asarray(image).flatten())
            labels.append(person.name)

    if not images:
        raise ValueError("No ORL images found. Check the per-person PGM directories.")

    train_images, test_images, train_labels, test_labels = train_test_split(
        np.asarray(images), np.asarray(labels), test_size=0.5, stratify=labels, random_state=42
    )
    return (train_images, train_labels), (test_images, test_labels)
