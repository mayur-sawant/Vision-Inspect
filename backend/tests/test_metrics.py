from __future__ import annotations

import numpy as np
import pytest

from backend.training.metrics import aupro, auroc, best_f1, binary_metrics


def test_auroc_perfect_random_and_ties():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
    assert auroc([1, 1], [0.1, 0.2]) is None


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300).astype(bool)
    scores = rng.normal(size=300) + labels * 0.7
    scores = np.round(scores, 1)  # force ties
    pos, neg = scores[labels], scores[~labels]
    pairwise = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (
        pos.size * neg.size)
    assert auroc(labels, scores) == pytest.approx(pairwise)


def test_binary_metrics_and_confusion():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert m["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert best_f1(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))["f1"] == 1.0


def test_aupro_perfect_and_none():
    masks = np.zeros((2, 32, 32), bool)
    masks[0, 5:10, 5:10] = True
    maps = masks.astype(np.float32) + np.random.default_rng(0).uniform(0, 0.1, masks.shape)
    assert aupro(masks, maps) == pytest.approx(1.0)
    assert aupro(np.zeros((1, 8, 8), bool), np.zeros((1, 8, 8))) is None
