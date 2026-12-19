"""
synthetic lesion phantoms.

why synthetic: this repo is a public demo of a radiomics workflow, so it can't
use clinical images. instead i generate 2d phantoms with two "outcome" classes
that differ in texture and shape the way real lesions do -- class 1 is coarser
and more irregular. the classes overlap on purpose, so the classifier has to
actually work for its accuracy.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

IMAGE_SIZE = 64


@dataclass
class Phantom:
    """one synthetic lesion: the image, its mask, and its class label."""

    image: np.ndarray  # float, arbitrary intensity units
    mask: np.ndarray  # bool, True inside the lesion
    label: int  # 0 = homogeneous class, 1 = heterogeneous class


def _irregular_mask(rng, irregularity):
    """
    a blob whose boundary wobbles.

    i build the radius as a sum of a few low-frequency sine waves rather than
    random noise, so the boundary stays smooth and closed. irregularity scales
    how far the radius departs from a circle, which is what shape features
    (circularity, elongation) end up measuring.
    """
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    cy, cx = IMAGE_SIZE / 2 + rng.normal(0, 1.5, 2)
    theta = np.arctan2(yy - cy, xx - cx)
    radius = rng.uniform(13, 17)

    wobble = np.zeros_like(theta)
    for k in (2, 3, 5):
        wobble += rng.uniform(0.5, 1.0) * np.sin(k * theta + rng.uniform(0, 2 * np.pi))
    boundary = radius * (1 + irregularity * wobble / 3)

    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return dist < boundary


def _texture(rng, coarseness, contrast):
    """
    textured intensity field.

    gaussian noise smoothed by a gaussian filter. the filter width sets the
    texture's spatial scale: a wider filter means coarser, blotchier texture,
    which is what glcm features pick up.
    """
    noise = rng.normal(0, 1, (IMAGE_SIZE, IMAGE_SIZE))
    smoothed = ndimage.gaussian_filter(noise, sigma=coarseness)
    smoothed /= smoothed.std() + 1e-9
    return 100 + contrast * smoothed


def make_phantom(rng, label):
    """one phantom of the given class."""
    if label == 0:
        # homogeneous: fine texture, low contrast, near-round boundary
        coarseness = rng.uniform(1.1, 2.5)
        contrast = rng.uniform(6.5, 14)
        irregularity = rng.uniform(0.07, 0.25)
    else:
        # heterogeneous: coarse texture, high contrast, irregular boundary
        coarseness = rng.uniform(1.9, 3.9)
        contrast = rng.uniform(10.5, 21)
        irregularity = rng.uniform(0.15, 0.39)

    mask = _irregular_mask(rng, irregularity)
    image = _texture(rng, coarseness, contrast)
    # background is flat and darker, as in a segmented region of interest
    image = np.where(mask, image, 40 + rng.normal(0, 2, image.shape))
    return Phantom(image=image, mask=mask, label=label)


def make_cohort(n_per_class=80, seed=0):
    """a balanced cohort of phantoms. returns a list in shuffled order."""
    rng = np.random.default_rng(seed)
    cohort = [make_phantom(rng, label) for label in (0, 1) for _ in range(n_per_class)]
    rng.shuffle(cohort)
    return cohort
