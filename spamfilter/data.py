"""Obtain the public UCI features and make disjoint, duplicate-free splits."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://archive.ics.uci.edu/static/public/94/spambase.zip"
DATA_SHA256 = "b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12"
WORDS = "make address all 3d our over remove internet order mail receive will people report addresses free business email you credit your font 000 money hp hpl george 650 lab labs telnet 857 data 415 85 technology 1999 parts pm direct cs meeting original project re edu table conference".split()
FEATURES = ["word_freq_" + w for w in WORDS] + ["char_freq_" + c for c in ";([!$#"] + ["capital_run_length_average", "capital_run_length_longest", "capital_run_length_total"]


def download(directory: Path | None = None) -> Path:
    directory = directory or ROOT / "data/raw"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "spambase.data"
    if not target.exists():
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                data = archive.read(target.name)
        if hashlib.sha256(data).hexdigest() != DATA_SHA256:
            raise ValueError("Spambase checksum differs from the recorded UCI file")
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Spambase checksum differs from the recorded UCI file")
    return target


def load_clean():
    raw = pd.read_csv(download(), header=None, names=FEATURES + ["spam"])
    if raw.shape != (4601, 58) or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Unexpected input shape or missing/nonfinite value")
    if (raw[FEATURES] < 0).any().any() or not set(raw.spam.unique()) <= {0, 1}:
        raise ValueError("Unexpected feature or target values")
    unique = raw.drop_duplicates().copy()
    conflicting = unique.duplicated(subset=FEATURES, keep=False)
    clean = unique.loc[~conflicting].copy()
    clean["raw_row_id"] = clean.index
    clean.reset_index(drop=True, inplace=True)
    audit = {
        "raw_rows": len(raw), "raw_spam": int(raw.spam.sum()),
        "raw_ham": int((raw.spam == 0).sum()), "features": len(FEATURES),
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_full_rows_removed": len(raw) - len(unique),
        "conflicting_unique_rows_removed": int(conflicting.sum()),
        "clean_rows": len(clean), "clean_spam": int(clean.spam.sum()),
        "clean_ham": int((clean.spam == 0).sum()),
        "source": SOURCE, "sha256": DATA_SHA256,
    }
    return clean, audit


def split_data(clean, seed=171):
    indices = np.arange(len(clean))
    development, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=clean.spam)
    train, validation = train_test_split(development, test_size=0.25, random_state=seed, stratify=clean.spam.iloc[development])
    splits = {"train": np.sort(train), "validation": np.sort(validation), "test": np.sort(test)}
    return splits
