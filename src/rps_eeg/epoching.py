"""Epoching and time binning (step 03, runs on the output of steps 01 + 02).

Steps per player:
1. load the cleaned data (``ica.load_cleaned``: 256 Hz, average reference, ICA)
2. cut epochs from -0.2 to 5 s around the start of each decision screen
3. build the labels from the player's point of view (own / other choice,
   outcome, previous game within the block)
4. drop the first game of each block (no previous game; same as the authors)
5. per phase (decision, response, feedback): summarise 250 ms bins with the
   median (authors: mean) and store the baseline value of the phase
6. save ``X`` (trials x channels x 20 bins), the baseline values and the labels

Differences to the authors:
- median instead of mean per bin (``config.BIN_STAT``)
- bins are half-open [start, stop), so every sample belongs to exactly one bin
  (the authors used ``>`` and ``<`` and left out the samples on the borders)
- the baseline is not subtracted here. Its value per trial, channel and phase
  is stored; the baseline regression is fitted inside the decoding on the
  training folds only.
"""
import time

import mne
import numpy as np
import pandas as pd

from . import config, loading, paths
from .ica import load_cleaned
from .preprocessing import write_log

RESPONSES = {0: "none", 1: "rock", 2: "paper", 3: "scissors"}


# --- Labels ----------------------------------------------------------------

def make_labels(
    events: pd.DataFrame, player: int, trials_per_block: int = config.TRIALS_PER_BLOCK
) -> pd.DataFrame:
    """Labels of all games from the point of view of one player.

        Columns:
            trial_num, block (1-12), trial_in_block (1-40)
            self, other: choice of this player / the opponent
                (0 none, 1 rock, 2 paper, 3 scissors)
            outcome: 1 draw, 2 this player wins, 3 opponent wins
            self_prev, other_prev: the choices in the previous game of the same
                block (NaN for the first game of a block)
            self_rt: response time of this player in s (100 = no response)

        Player numbers refer to events.tsv (the swapped EEG channels are handled
        in ``loading.pick_player``).
        """
    other = 2 if player == 1 else 1
    labels = pd.DataFrame({
        "trial_num": events["trial_num"].to_numpy(),
        "self": events[f"player{player}_resp"].to_numpy(),
        "other": events[f"player{other}_resp"].to_numpy(),
        "self_rt": events[f"player{player}_rt"].to_numpy(),
    })
    outcome = events["outcome"].to_numpy()
    if player == 2:  # events.tsv codes 2 = player 1 wins, 3 = player 2 wins
        outcome = np.select([outcome == 2, outcome == 3], [3, 2], outcome)
    labels["outcome"] = outcome

    labels["block"] = (labels["trial_num"] - 1) // trials_per_block + 1
    labels["trial_in_block"] = (labels["trial_num"] - 1) % trials_per_block + 1
    for col in ("self", "other"):
        labels[f"{col}_prev"] = labels.groupby("block")[col].shift(1)
    return labels[[
        "trial_num", "block", "trial_in_block", "self", "other", "outcome",
        "self_prev", "other_prev", "self_rt",
    ]]


# --- Epochs and bins -------------------------------------------------------

def make_epochs(
    raw: mne.io.Raw,
    events: pd.DataFrame,
    labels: pd.DataFrame,
    tmin: float = config.EPOCH_TMIN,
    tmax: float = config.EPOCH_TMAX,
) -> mne.Epochs:
    """Epochs around the start of every decision screen (one per game).

        The onsets come from ``events.tsv`` (in seconds), so the epochs are in
        the same order as the labels, which are attached as metadata. No
        baseline correction and no rejection here.
        """
    samples = raw.time_as_index(events["onset"].to_numpy()) + raw.first_samp
    mne_events = np.column_stack(
        [samples, np.zeros(len(samples), int), np.ones(len(samples), int)]
    )
    return mne.Epochs(
        raw, mne_events, event_id={"decision": 1}, tmin=tmin, tmax=tmax,
        baseline=None, picks="eeg", metadata=labels.reset_index(drop=True),
        reject_by_annotation=False, preload=True, verbose=False,
    )


def _summarise(data: np.ndarray, mask: np.ndarray, stat: str) -> np.ndarray:
    """Median or mean over the time samples in ``mask`` (last axis)."""
    func = {"median": np.median, "mean": np.mean}[stat]
    return func(data[..., mask], axis=-1)


def bin_phases(
    epochs: mne.Epochs,
    phases: dict = config.PHASES,
    bin_width: float = config.BIN_WIDTH,
    stat: str = config.BIN_STAT,
) -> dict:
    """Summarise each phase in time bins and get the baseline value per phase.

        Bins are half-open [start, start + bin_width), so every sample belongs
        to exactly one bin.

        Returns:
            Dict with
            ``X``: (n_trials, n_channels, n_bins) binned data in V,
            ``baseline``: (n_trials, n_channels, n_phases) baseline value per phase,
            ``bin_start``, ``bin_stop``: bin edges in s (relative to the decision
            screen), ``bin_phase``: index of the phase of each bin,
            ``phase_names``, ``ch_names``.
        """
    data = epochs.get_data()          # (n_trials, n_channels, n_times)
    times = epochs.times
    eps = 1e-9                         # floating point tolerance at bin edges

    bins, starts, stops, bin_phase, baselines = [], [], [], [], []
    for p, spec in enumerate(phases.values()):
        bl_start, bl_stop = spec["baseline"]
        bl_mask = (times >= bl_start - eps) & (times < bl_stop - eps)
        baselines.append(_summarise(data, bl_mask, stat))

        start, stop = spec["window"]
        n_bins = int(round((stop - start) / bin_width))
        for b in range(n_bins):
            b_start = start + b * bin_width
            b_stop = b_start + bin_width
            mask = (times >= b_start - eps) & (times < b_stop - eps)
            bins.append(_summarise(data, mask, stat))
            starts.append(b_start)
            stops.append(b_stop)
            bin_phase.append(p)

    return {
        "X": np.stack(bins, axis=-1),
        "baseline": np.stack(baselines, axis=-1),
        "bin_start": np.array(starts),
        "bin_stop": np.array(stops),
        "bin_phase": np.array(bin_phase),
        "phase_names": np.array(list(phases)),
        "ch_names": np.array(epochs.ch_names),
    }


def load_features(pair: int, player: int) -> tuple[dict, pd.DataFrame]:
    """Load the step-03 output of one player.

        Returns:
            Tuple of the feature dict (see ``bin_phases``) and the labels
            (one row per trial, same order as ``X``).
        """
    with np.load(paths.features_file(pair, player)) as f:
        features = {key: f[key] for key in f.files}
    labels = pd.read_csv(paths.labels_file(pair, player), sep="\t")
    return features, labels


# --- Pipeline --------------------------------------------------------------

def epoch_player(pair: int, player: int, save: bool = True) -> tuple[dict, pd.DataFrame]:
    """Run the epoching step for ONE player.

        Returns:
            Tuple of the feature dict (see ``bin_phases``) and the labels.
        """
    t_start = time.perf_counter()
    raw = load_cleaned(pair, player)
    events = loading.load_events(pair)
    labels = make_labels(events, player)

    epochs = make_epochs(raw, events, labels)
    if config.DROP_FIRST_TRIAL_OF_BLOCK:
        epochs = epochs[epochs.metadata["trial_in_block"] > 1]
    features = bin_phases(epochs)
    labels = epochs.metadata.reset_index(drop=True)

    log = {
        "n_trials": int(features["X"].shape[0]),
        "n_channels": int(features["X"].shape[1]),
        "n_bins": int(features["X"].shape[2]),
        "n_no_response_self": int((labels["self"] == 0).sum()),
        "n_no_response_other": int((labels["other"] == 0).sum()),
        "choices_self": {RESPONSES[k]: int(v) for k, v in labels["self"].value_counts().sort_index().items()},
        "runtime_s": {"total": round(time.perf_counter() - t_start, 1)},
    }

    if save:
        paths.deriv_dir(pair).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(paths.features_file(pair, player), **features)
        labels.to_csv(paths.labels_file(pair, player), sep="\t", index=False)
        write_log(pair, player, log, path=paths.epoch_log_file(pair, player))
    return features, labels


def epoch_pair(pair: int, players=(1, 2), overwrite: bool = False) -> None:
    """Run the epoching step for the players of one pair.

        Players without ICA (step 02) are skipped with a message. Players whose
        features file already exists are skipped unless ``overwrite`` is True.
        """
    for player in players:
        label = f"{paths.sub_label(pair)} player-{player}"
        if not paths.ica_file(pair, player).exists():
            print(f"{label}: no step-02 output, skipped")
            continue
        if not overwrite and paths.features_file(pair, player).exists():
            print(f"{label}: features exist, skipped")
            continue
        features, labels = epoch_player(pair, player)
        print(f"{label}: {features['X'].shape[0]} trials x "
              f"{features['X'].shape[1]} channels x {features['X'].shape[2]} bins")
