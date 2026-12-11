"""Time-resolved decoding (step 04, runs on the output of step 03).

For every 250 ms bin, a classifier predicts a label (e.g. the player's own
choice: rock / paper / scissors) from the 64-channel pattern of that bin.

Per player and target:
1. leave out trials without a label (no response, first game of a block for
   the previous-game targets)
2. 10-fold cross-validation, stratified by class (like the authors)
3. inside every fold, fitted on the training trials only:
   - baseline regression: per channel and bin, the part of the signal that
     the baseline value of its phase predicts is removed (Alday 2019)
4. pseudo-trials: average groups of 4 trials of the same class, separately in
   training and test set (like the authors)
5. LDA with shrinkage 0.01 (like the authors' regularised LDA)
6. balanced accuracy per bin; chance is 1/3
7. repeat with new random folds and groups, average the accuracies

``decode_permuted`` gives a null distribution (shuffled labels) to judge how
much a single player's accuracy scatters around chance.
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from . import config
from .epoching import load_features

TARGETS = {
    "self": "own choice",
    "other": "opponent's choice",
    "self_prev": "own previous choice",
    "other_prev": "opponent's previous choice",
}


# --- Building blocks -------------------------------------------------------

def baseline_regression(x_train, x_test, bl_train, bl_test):
    """Remove the part of the signal that the baseline value predicts.

        Per channel and bin, a line ``x = a + b * baseline`` is fitted on the
        training trials. ``b * (baseline - mean baseline)`` is then subtracted
        from training and test trials with the training estimate of ``b``, so
        no information from the test trials is used.

        Args:
            x_train, x_test: (n_trials, n_channels, n_bins)
            bl_train, bl_test: baseline value of the bin's phase, same shape

        Returns:
            Corrected ``x_train`` and ``x_test``.
        """
    bl_mean = bl_train.mean(axis=0)
    bl_centered = bl_train - bl_mean
    x_centered = x_train - x_train.mean(axis=0)
    slope = (bl_centered * x_centered).sum(axis=0) / (bl_centered ** 2).sum(axis=0)
    return x_train - slope * bl_centered, x_test - slope * (bl_test - bl_mean)


def subtract_baseline(x, bl):
    """Classic baseline correction (the authors' approach), for comparison."""
    return x - bl


def make_pseudo_trials(x, y, size, rng):
    """Average random groups of ``size`` trials of the same class.

        Leftover trials of a class (fewer than ``size``) are not used. A class
        with fewer than ``size`` trials gets no pseudo-trial.

        Args:
            x: (n_trials, ...) data
            y: (n_trials,) class labels
            size: trials per pseudo-trial
            rng: numpy random generator

        Returns:
            Pseudo-trials and their labels.
        """
    xs, ys = [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n = len(idx) // size
        if n == 0:
            continue
        groups = idx[: n * size].reshape(n, size)
        xs.append(x[groups].mean(axis=1))
        ys.extend([cls] * n)
    return np.concatenate(xs), np.array(ys)


def decode_timecourse(
    X: np.ndarray,
    y: np.ndarray,
    baseline: np.ndarray,
    bin_phase: np.ndarray,
    baseline_mode: str = config.BASELINE_MODE,
    n_folds: int = config.N_FOLDS,
    pseudo_size: int = config.PSEUDO_TRIAL_SIZE,
    n_repeats: int = config.DECODING_REPEATS,
    shrinkage: float = config.LDA_SHRINKAGE,
    random_state: int = config.RANDOM_STATE,
) -> np.ndarray:
    """Balanced decoding accuracy for every time bin.

        Args:
            X: (n_trials, n_channels, n_bins) binned data (step 03)
            y: (n_trials,) labels; trials with label 0 or NaN are left out
            baseline: (n_trials, n_channels, n_phases) baseline values (step 03)
            bin_phase: (n_bins,) phase index of each bin
            baseline_mode: "regression" (ours), "subtract" (authors) or "none"
            n_folds: cross-validation folds
            pseudo_size: trials averaged per pseudo-trial
            n_repeats: repetitions with new random folds and groups
            shrinkage: LDA shrinkage (regularisation)
            random_state: seed

        Returns:
            (n_repeats, n_bins) balanced accuracies, averaged over folds.
        """
    keep = np.isfinite(y) & (y > 0)
    X = X[keep] * 1e6                       # V -> µV (numerically nicer)
    bl = baseline[keep][:, :, bin_phase] * 1e6
    y = y[keep].astype(int)
    n_bins = X.shape[2]

    acc = np.zeros((n_repeats, n_bins))
    for rep in range(n_repeats):
        rng = np.random.default_rng(random_state + rep)
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=random_state + rep)
        fold_acc = []
        for train, test in folds.split(X[:, 0, 0], y):
            x_tr, x_te = X[train], X[test]
            if baseline_mode == "regression":
                x_tr, x_te = baseline_regression(x_tr, x_te, bl[train], bl[test])
            elif baseline_mode == "subtract":
                x_tr, x_te = subtract_baseline(x_tr, bl[train]), subtract_baseline(x_te, bl[test])

            p_tr, py_tr = make_pseudo_trials(x_tr, y[train], pseudo_size, rng)
            p_te, py_te = make_pseudo_trials(x_te, y[test], pseudo_size, rng)

            scores = np.empty(n_bins)
            for b in range(n_bins):
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)
                lda.fit(p_tr[:, :, b], py_tr)
                scores[b] = balanced_accuracy_score(py_te, lda.predict(p_te[:, :, b]))
            fold_acc.append(scores)
        acc[rep] = np.mean(fold_acc, axis=0)
    return acc


def decode_permuted(
    X, y, baseline, bin_phase, n_permutations: int = 20,
    random_state: int = config.RANDOM_STATE, **kwargs,
) -> np.ndarray:
    """Null distribution: decode with randomly shuffled labels.

        Shows how much the accuracy scatters around chance for this player
        when there is nothing to decode. Each permutation uses one repetition.

        Returns:
            (n_permutations, n_bins) accuracies.
        """
    rng = np.random.default_rng(random_state)
    keep = np.isfinite(y) & (y > 0)
    null = []
    for i in range(n_permutations):
        y_perm = y.copy()
        y_perm[keep] = rng.permutation(y[keep])
        acc = decode_timecourse(X, y_perm, baseline, bin_phase, n_repeats=1,
                                random_state=random_state + 1000 + i, **kwargs)
        null.append(acc[0])
    return np.array(null)


# --- Pipeline --------------------------------------------------------------

def decode_player(pair: int, player: int, targets=tuple(TARGETS), **kwargs) -> dict:
    """Decode all targets for ONE player from its step-03 features.

        Returns:
            Dict with ``acc`` (target -> (n_repeats, n_bins) array), the bin
            edges and phase indices, the number of usable trials per target and
            the chance level.
        """
    features, labels = load_features(pair, player)
    result = {
        "acc": {},
        "n_trials": {},
        "bin_start": features["bin_start"],
        "bin_stop": features["bin_stop"],
        "bin_phase": features["bin_phase"],
        "phase_names": features["phase_names"],
        "chance": 1 / 3,
    }
    for target in targets:
        y = labels[target].to_numpy(dtype=float)
        result["acc"][target] = decode_timecourse(
            features["X"], y, features["baseline"], features["bin_phase"], **kwargs
        )
        result["n_trials"][target] = int((np.isfinite(y) & (y > 0)).sum())
    return result
