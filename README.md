# radiomics feature pipeline

take a set of images with segmented regions, turn each region into a vector of
quantitative features, cut that vector down to the features that carry signal,
and classify

**the images here are synthetic.** my lab's work uses clinical imaging, which
can't go in a public repo.

![example phantoms](figures/01_phantoms.png)

## what it does

```
phantom lesions  ->  feature extraction  ->  LASSO selection  ->  RBF SVM
 (160 images)        (21 features)           (5 features)        (held-out test)
```

| step | what happens | why |
|---|---|---|
| **phantoms** | 160 synthetic lesions, two classes: one coarse and irregular, one smooth and round | the classes overlap on purpose, so the model has to earn its accuracy |
| **features** | 21 features per lesion: shape, first-order intensity, GLCM texture | these are the first three feature classes pyradiomics computes |
| **selection** | L1-penalised logistic regression; features w/ zero weight are dropped | 21 features from 112 training cases is too many, fewer features generalise better and are easier to explain! |
| **model** | RBF-kernel SVM | the classes differ on several features at once and the boundary isn't a straight line |

## results

```
features kept by LASSO (5): firstorder_std, glcm_correlation, shape_elongation,
                            shape_circularity, firstorder_iqr
5-fold CV accuracy on training set: 0.885 +/- 0.060
held-out accuracy: 0.917    AUC: 0.936
```

![lasso selection](figures/02_lasso_selection.png)

LASSO keeps 5 of 21 and drops 16. the survivors are the ones i'd expect given
how the phantoms are built, with two texture measures, two shape measures and one
spread-of-intensity measure. the dropped features are mostly redundant since mean,
median and the percentiles all say roughly the same thing about a flat-ish
intensity distribution.

![performance](figures/03_performance.png)

held-out accuracy (0.917) coming out above cross-validated accuracy (0.885) is
not the model getting better on new data. the test set is 48 lesions, so a
couple of cases either way moves the number by abt 4 points. the CV figure is the
more trustworthy of the two.

## running it

```bash
pip install -r requirements.txt
python -m src.pipeline      # regenerates every figure and prints the results
pytest -v                   # 11 tests
```

## notes on the implementation

this project is actively blossoming and the pipeline is subject to change over the next year or so 

## files

```
src/phantom.py     synthetic lesion generation
src/features.py    shape, first-order and GLCM feature extraction
src/pipeline.py    split -> scale -> select -> classify, plus figures
tests/             11 pytest tests
```
