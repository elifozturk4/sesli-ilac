import numpy as np
import pytest

pytest.importorskip("ultralytics")  # Ultralytics yalnız eğitim ortamında kurulu

from guven_araligi import bootstrap, score


def stats(hits: list[bool]) -> dict[str, list]:
    """Her görüntüde tek gerçek kutu (sınıf 0) ve tek tahmin; tahmin doğruysa tp[0] = True."""
    n = len(hits)
    return {"tp": [np.full((1, 10), h) for h in hits], "conf": [np.array([0.9])] * n,
            "pred_cls": [np.array([0.0])] * n, "target_cls": [np.array([0.0])] * n}


def test_score_matches_known_values():
    p, r, map50, _ = score(stats([True] * 8 + [False] * 2), np.arange(10))
    assert (p, r) == (0.8, 0.8)
    assert 0.79 < map50 < 0.81


def test_bootstrap_interval_contains_point_and_is_repeatable():
    s = stats([True] * 8 + [False] * 2)
    low, high = bootstrap(s, 100, 42)["duyarlilik"]
    assert low <= 0.8 <= high
    assert bootstrap(s, 100, 42) == bootstrap(s, 100, 42)
