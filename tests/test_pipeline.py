"""
tests for the radiomics pipeline.

these aren't testing that the model is accurate -- accuracy depends on the data
and isn't a property i can assert. they test the things that would silently
corrupt a result: wrong shapes, NaNs leaking out of a feature, a scaler fit on
the wrong data, or a run that isn't reproducible.
"""

import numpy as np
import pytest

from src.features import extract, extract_cohort, glcm_features, shape_features
from src.phantom import make_cohort, make_phantom
from src.pipeline import run


@pytest.fixture(scope="module")
def cohort():
    return make_cohort(n_per_class=10, seed=3)


def test_cohort_is_balanced(cohort):
    labels = [p.label for p in cohort]
    assert labels.count(0) == labels.count(1) == 10


def test_phantom_mask_is_nonempty_and_smaller_than_image(cohort):
    for p in cohort:
        n_inside = p.mask.sum()
        assert n_inside > 50, "mask collapsed to almost nothing"
        assert n_inside < p.mask.size, "mask swallowed the whole image"


def test_features_are_finite(cohort):
    """a NaN here would propagate silently into the model and poison it."""
    table, _ = extract_cohort(cohort)
    assert np.isfinite(table.to_numpy()).all()


def test_feature_table_shape(cohort):
    table, labels = extract_cohort(cohort)
    assert table.shape[0] == len(cohort) == len(labels)
    assert table.shape[1] == 21


def test_extraction_is_deterministic(cohort):
    """same lesion in, same numbers out -- no hidden randomness in extraction."""
    first = extract(cohort[0].image, cohort[0].mask)
    second = extract(cohort[0].image, cohort[0].mask)
    assert first == second


def test_circularity_is_bounded():
    """
    4*pi*A/P^2 can't exceed 1 for a real shape, and a blob shouldn't be near 0.
    a value outside this range means the perimeter or area is being measured
    wrong, which is the classic shape-feature bug.
    """
    rng = np.random.default_rng(0)
    for label in (0, 1):
        p = make_phantom(rng, label)
        c = shape_features(p.mask)["shape_circularity"]
        assert 0.2 < c <= 1.05


def test_glcm_ignores_background():
    """
    the background is flat, so if it were included it would dominate the glcm
    and two lesions with different textures would score almost the same.
    """
    rng = np.random.default_rng(1)
    smooth = make_phantom(rng, 0)
    coarse = make_phantom(rng, 1)
    assert glcm_features(smooth.image, smooth.mask) != glcm_features(coarse.image, coarse.mask)


def test_empty_mask_raises():
    rng = np.random.default_rng(2)
    p = make_phantom(rng, 0)
    with pytest.raises(ValueError):
        shape_features(np.zeros_like(p.mask))


def test_run_is_reproducible():
    """same seed, same result -- otherwise a reported number can't be checked."""
    a = run(n_per_class=20, seed=7, make_figures=False)
    b = run(n_per_class=20, seed=7, make_figures=False)
    assert a["accuracy"] == b["accuracy"]
    assert a["selected"] == b["selected"]


def test_lasso_actually_selects():
    """selection should drop features, not pass everything through."""
    r = run(n_per_class=20, seed=7, make_figures=False)
    assert 0 < len(r["selected"]) < r["n_features"]


def test_model_beats_chance():
    """
    a weak threshold on purpose: the point is to catch a pipeline that's wired
    up wrong (shuffled labels, a scaler applied twice), not to assert a score.
    """
    r = run(n_per_class=40, seed=5, make_figures=False)
    assert r["accuracy"] > 0.65
