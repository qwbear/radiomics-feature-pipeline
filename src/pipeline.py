"""
end-to-end radiomics pipeline: phantoms -> features -> LASSO selection -> SVM.

run it with:  python -m src.pipeline

the ordering below is the part that matters most, and it's the part that's
easiest to get wrong. the train/test split happens before anything is fit. the
scaler, the LASSO selector and the SVM are all fit on the training set only,
then applied to the test set. if the scaler or the selector sees the test data,
the test accuracy is optimistic and the model looks better than it is -- this
is data leakage, and in a small cohort it can be worth several accuracy points.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract_cohort
from .phantom import make_cohort

SEED = 11
FIGURES = Path(__file__).resolve().parent.parent / "figures"

# muted, colourblind-safe, no red/green pairing
INK = "#2F2A26"
AMBER = "#C77D34"
SLATE = "#4A6670"
GREY = "#9B8574"


def style():
    """shared look for every figure in this repo."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 8,
            "axes.titlelocation": "left",
            "axes.titleweight": "regular",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def select_features(X_train, y_train, n_keep=8, min_keep=3):
    """
    LASSO feature selection.

    L1-penalised logistic regression drives most coefficients to exactly zero,
    so the features with non-zero weight are the ones the model actually uses.
    that matters here because there are more features than i'd want to hand an
    SVM from a cohort this small -- fewer, stronger features generalise better
    and are easier to explain to a clinician.

    C is the inverse of the penalty strength: smaller C, stronger penalty,
    fewer surviving features. a single fixed C is fragile, because on a small
    training set a strong penalty can zero out *every* feature and leave the
    SVM with nothing to fit. so i walk a ladder of C values from strongest to
    weakest and stop at the first one that keeps at least min_keep features.
    that keeps the penalty as strong as the data allows without the pipeline
    collapsing on a small cohort.
    """
    weights = None
    for C in (0.02, 0.05, 0.08, 0.15, 0.3, 0.6, 1.0, 3.0):
        lasso = LogisticRegression(
            penalty="l1", solver="liblinear", C=C, random_state=SEED, max_iter=5000
        )
        lasso.fit(X_train, y_train)
        weights = pd.Series(np.abs(lasso.coef_[0]), index=X_train.columns)
        if (weights > 0).sum() >= min_keep:
            break

    kept = weights[weights > 0].sort_values(ascending=False).head(n_keep)
    if kept.empty:
        raise RuntimeError("LASSO dropped every feature at every penalty tried")
    return list(kept.index), weights


def plot_examples(phantoms, path):
    """two phantoms per class, so a reader can see what the classes look like."""
    style()
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.6))
    picks = [p for p in phantoms if p.label == 0][:2] + [p for p in phantoms if p.label == 1][:2]
    names = ["homogeneous", "homogeneous", "heterogeneous", "heterogeneous"]

    for ax, p, name in zip(axes.ravel(), picks, names):
        ax.imshow(p.image, cmap="bone")
        ax.contour(p.mask, levels=[0.5], colors=[AMBER], linewidths=1.2)
        ax.set_title(name, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("class 1 lesions are coarser and less round", fontsize=9, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_selection(weights, kept, path):
    """
    the LASSO weights that survived.

    features with zero weight are dropped entirely rather than drawn as empty
    bars -- the count goes in the subtitle instead, which says the same thing
    in less space.
    """
    style()
    nonzero = weights[weights > 0].sort_values()[::-1][::-1]
    n_dropped = int((weights == 0).sum())

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.barh(range(len(nonzero)), nonzero.values, color=AMBER)
    ax.set_yticks(range(len(nonzero)))
    ax.set_yticklabels([n.replace("_", " ") for n in nonzero.index])
    ax.set_xlabel("|LASSO coefficient|")
    ax.set_title(f"LASSO keeps {len(nonzero)} features, drops {n_dropped}")
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_performance(y_test, y_pred, y_score, path):
    """confusion matrix and ROC curve side by side."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["homogeneous", "heterogeneous"],
        ax=axes[0],
        cmap="copper_r",
        colorbar=False,
    )
    axes[0].set_xlabel("predicted")
    axes[0].set_ylabel("true")
    axes[0].set_title("confusion matrix (held-out set)")

    RocCurveDisplay.from_predictions(y_test, y_score, ax=axes[1], name="RBF SVM")
    axes[1].plot([0, 1], [0, 1], ls="--", lw=1, color=GREY)
    axes[1].set_title("ROC curve")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    for line in axes[1].get_lines():
        line.set_color(AMBER)
        line.set_linewidth(2)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(n_per_class=80, seed=SEED, make_figures=True):
    """the whole pipeline. returns a dict of results."""
    FIGURES.mkdir(exist_ok=True)

    cohort = make_cohort(n_per_class=n_per_class, seed=seed)
    X, y = extract_cohort(cohort)

    # split first -- everything after this point is fit on the training set only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    kept, weights = select_features(X_train_s, y_train)

    # rbf kernel: the classes differ in several features at once and the
    # boundary between them isn't a straight line in feature space
    model = SVC(kernel="rbf", random_state=seed)
    model.fit(X_train_s[kept], y_train)

    y_pred = model.predict(X_test_s[kept])
    # decision_function is the signed distance to the boundary -- the natural
    # score for an SVM ROC, and it avoids refitting the model for probabilities
    y_score = model.decision_function(X_test_s[kept])
    cv = cross_val_score(SVC(kernel="rbf", random_state=seed), X_train_s[kept], y_train, cv=5)

    results = {
        "n_lesions": len(cohort),
        "n_features": X.shape[1],
        "selected": kept,
        "accuracy": float((y_pred == y_test).mean()),
        "auc": float(roc_auc_score(y_test, y_score)),
        "cv_mean": float(cv.mean()),
        "cv_std": float(cv.std()),
        "report": classification_report(
            y_test, y_pred, target_names=["homogeneous", "heterogeneous"], digits=3
        ),
    }

    if make_figures:
        plot_examples(cohort, FIGURES / "01_phantoms.png")
        plot_selection(weights, kept, FIGURES / "02_lasso_selection.png")
        plot_performance(y_test, y_pred, y_score, FIGURES / "03_performance.png")

    return results


if __name__ == "__main__":
    r = run()
    print(f"lesions: {r['n_lesions']}   features extracted: {r['n_features']}")
    print(f"features kept by LASSO ({len(r['selected'])}): {', '.join(r['selected'])}")
    print(f"5-fold CV accuracy on training set: {r['cv_mean']:.3f} +/- {r['cv_std']:.3f}")
    print(f"held-out accuracy: {r['accuracy']:.3f}   AUC: {r['auc']:.3f}")
    print()
    print(r["report"])
