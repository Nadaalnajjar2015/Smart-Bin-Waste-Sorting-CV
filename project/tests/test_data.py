"""Dataset and split integrity (Phase 2 requirement: >=200 labelled images, justified train/val/test split)."""
import os

import cv2

from conftest import WORK

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def test_split_sizes(split):
    assert len(split) == 2527
    counts = split["split"].value_counts().to_dict()
    assert counts == {"train": 1768, "val": 379, "test": 380}


def test_classes(split):
    assert sorted(split["label"].unique()) == CLASSES


def test_no_leakage_between_splits(split):
    groups = {s: set(split.loc[split["split"] == s, "path"]) for s in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    assert split["path"].is_unique


def test_split_is_stratified(split):
    overall = split["label"].value_counts(normalize=True)
    for s in ("train", "val", "test"):
        part = split.loc[split["split"] == s, "label"].value_counts(normalize=True)
        assert (part - overall).abs().max() < 0.01, f"{s} class ratios differ from the full dataset"


def test_every_file_exists_and_decodes(split):
    bad = []
    for p in split["path"]:
        img = cv2.imread(os.path.join(WORK, p), cv2.IMREAD_COLOR)
        if img is None or img.shape != (384, 512, 3):
            bad.append(p)
    assert not bad, f"{len(bad)} unreadable or wrongly sized images, e.g. {bad[:3]}"
