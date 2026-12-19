"""
radiomic feature extraction.

these are the three feature classes pyradiomics computes first: shape,
first-order intensity statistics, and glcm texture. i implemented them with
numpy and scikit-image instead of calling pyradiomics, for two reasons:

  1. pyradiomics pins old numpy/SimpleITK versions and often won't build on a
     current python, so a demo repo that depends on it is a repo nobody can run.
  2. writing the features out makes the definitions visible, which is the point
     of a teaching demo.

definitions follow the IBSI reference where i could check them, so the numbers
are comparable in kind to pyradiomics output -- but this is not a validated
drop-in replacement, and real analyses should use pyradiomics itself.
"""

import numpy as np
from scipy import stats
from skimage import measure
from skimage.feature import graycomatrix, graycoprops

N_GRAY_LEVELS = 32


def shape_features(mask):
    """
    size and boundary shape of the region of interest.

    circularity is 4*pi*area / perimeter^2: 1.0 for a perfect circle, lower as
    the boundary gets more convoluted. elongation is the ratio of the minor to
    the major axis of the best-fit ellipse, so 1.0 is round and small is long
    and thin.
    """
    labeled = measure.label(mask.astype(int))
    props = measure.regionprops(labeled)
    if not props:
        raise ValueError("mask is empty -- no region to measure")
    region = max(props, key=lambda p: p.area)  # largest component if mask is split

    perimeter = region.perimeter or 1e-9
    major = region.axis_major_length or 1e-9
    return {
        "shape_area": float(region.area),
        "shape_perimeter": float(perimeter),
        "shape_circularity": float(4 * np.pi * region.area / perimeter**2),
        "shape_elongation": float(region.axis_minor_length / major),
        "shape_solidity": float(region.solidity),
    }


def firstorder_features(values):
    """
    intensity statistics, ignoring where each voxel sits.

    entropy here is shannon entropy of a 32-bin histogram of the intensities:
    high when intensities are spread evenly across the range, low when they
    cluster. uniformity (sum of squared bin probabilities) is its counterpart.
    """
    hist, _ = np.histogram(values, bins=N_GRAY_LEVELS)
    p = hist / hist.sum()
    nonzero = p[p > 0]

    return {
        "firstorder_mean": float(values.mean()),
        "firstorder_median": float(np.median(values)),
        "firstorder_std": float(values.std(ddof=1)),
        "firstorder_skewness": float(stats.skew(values)),
        "firstorder_kurtosis": float(stats.kurtosis(values)),
        "firstorder_range": float(values.max() - values.min()),
        "firstorder_iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
        "firstorder_p10": float(np.percentile(values, 10)),
        "firstorder_p90": float(np.percentile(values, 90)),
        "firstorder_entropy": float(-np.sum(nonzero * np.log2(nonzero))),
        "firstorder_uniformity": float(np.sum(p**2)),
    }


def _discretize(image, mask):
    """
    bin intensities to a fixed number of gray levels inside the mask.

    glcm needs integer levels. i bin on the range inside the mask only, so the
    background can't stretch the range and flatten the lesion's texture. voxels
    outside the mask get level 0, which i exclude from the glcm below.
    """
    values = image[mask]
    lo, hi = values.min(), values.max()
    scaled = (image - lo) / (hi - lo + 1e-9)
    levels = np.clip((scaled * (N_GRAY_LEVELS - 1)).astype(int) + 1, 1, N_GRAY_LEVELS)
    return np.where(mask, levels, 0)


def glcm_features(image, mask):
    """
    gray level co-occurrence matrix texture features.

    the glcm counts how often pairs of gray levels sit next to each other. i
    average over four directions (0, 45, 90, 135 degrees) so the features don't
    depend on how the lesion happens to be rotated -- the usual choice when
    there's no meaningful orientation in the image.

    contrast is high when neighbouring voxels differ a lot (coarse, blotchy).
    homogeneity is its inverse. correlation measures how predictable a voxel is
    from its neighbour.
    """
    levels = _discretize(image, mask)
    glcm = graycomatrix(
        levels,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=N_GRAY_LEVELS + 1,
        symmetric=True,
        normed=False,
    )
    # drop level 0 (outside the mask) so background pairs don't count
    glcm = glcm[1:, 1:, :, :].astype(float)
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    glcm /= np.where(totals == 0, 1, totals)

    out = {}
    for name in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        out[f"glcm_{name}"] = float(np.mean(graycoprops(glcm, name)))
    return out


def extract(image, mask):
    """all features for one lesion, as a flat dict."""
    values = image[mask].astype(float)
    return {**shape_features(mask), **firstorder_features(values), **glcm_features(image, mask)}


def extract_cohort(phantoms):
    """
    features for a list of phantoms.

    returns (feature table, labels). the table is a pandas DataFrame with one
    row per lesion and one column per feature.
    """
    import pandas as pd

    rows = [extract(p.image, p.mask) for p in phantoms]
    labels = np.array([p.label for p in phantoms])
    return pd.DataFrame(rows), labels
