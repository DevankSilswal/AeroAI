import numpy as np
import pandas as pd

from aeroai.train import make_folds, skill_ci


def test_skill_ci_excludes_zero_for_a_clearly_better_model():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 30, 400)
    base = y + rng.normal(0, 20, 400)
    model = y + rng.normal(0, 10, 400)
    lo, hi = skill_ci(y, model, base)
    assert lo > 0.2 and hi > lo


def test_skill_ci_straddles_zero_for_identical_models():
    rng = np.random.default_rng(1)
    y = rng.normal(100, 30, 400)
    base = y + rng.normal(0, 20, 400)
    lo, hi = skill_ci(y, base.copy(), base)
    assert lo == hi == 0.0


def test_skill_ci_is_wide_for_noisy_similar_models():
    rng = np.random.default_rng(2)
    y = rng.normal(100, 30, 300)
    a = y + rng.normal(0, 20, 300)
    b = y + rng.normal(0, 20, 300)
    lo, hi = skill_ci(y, a, b)
    assert lo < 0 < hi


def test_folds_are_chronological_and_train_precedes_test():
    dates = pd.date_range("2022-01-01", periods=1500, freq="D")
    folds = make_folds(dates, n_splits=4, test_days=90, min_train_days=365)
    assert len(folds) == 4
    for tr, te in folds:
        assert dates[tr].max() < dates[te].min()
    assert dates[folds[-1][1]].max() == dates.max()
