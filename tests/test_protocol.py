import numpy as np
from spamfilter.data import FEATURES, load_clean, split_data
from spamfilter.metrics import evaluate, select_threshold


def test_clean_splits_have_no_identical_feature_vectors():
    clean, audit = load_clean()
    split = split_data(clean)
    fingerprints = {k: {tuple(x) for x in clean.iloc[ix][FEATURES].to_numpy()} for k, ix in split.items()}
    assert not fingerprints["train"] & fingerprints["test"]
    assert not fingerprints["train"] & fingerprints["validation"]
    assert not fingerprints["validation"] & fingerprints["test"]
    assert sum(map(len, split.values())) == len(clean)
    assert audit["missing_values"] == 0


def test_threshold_obeys_asymmetric_cost_and_ties():
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .8, .7, .9])
    t = select_threshold(y, p, 10)
    m = evaluate(y, p, t, 10)
    assert m["fp"] == 0 and m["fn"] == 1
    assert np.isclose(m["cost_per_email"], .25)
    assert select_threshold(y, p, 1) >= .8


def test_equal_scores_can_select_all_legitimate():
    y, p = np.array([0, 0, 1]), np.ones(3)
    t = select_threshold(y, p, 10)
    assert t > 1 and np.sum(p >= t) == 0
