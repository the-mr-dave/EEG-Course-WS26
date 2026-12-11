"""All parameters of our pipeline in one place.

Only values, no logic. Functions take these values as default arguments, so a
single value can still be changed for a test (e.g. in a notebook) without
editing this file. The values used in a run are written to the log of each
player (see ``preprocessing.write_log``).
"""

# --- General ---------------------------------------------------------------
RANDOM_STATE = 42  # seed for everything random (pyprep RANSAC, ICA)

# --- Annotations -----------------------------------------------------------
GAME_DURATION = 5.0     # s, decision 2 s + response 2 s + feedback 1 s
PAUSE_MIN_GAP = 10.0    # s, gap between two game onsets that counts as a pause
                        # (games normally start every 5 s)

# --- Bad channels (pyprep) -------------------------------------------------
BADS_DETECTION_SFREQ = 256.0  # Hz, detection runs on a resampled copy (8x faster);
                              # interpolation still happens on the 2048 Hz data
PYPREP_RANSAC = True

# --- Resampling ------------------------------------------------------------
TARGET_SFREQ = 256.0       # Hz, same as the authors
RESAMPLE_METHOD = "polyphase"  # like MATLAB's resample (used by the authors)

# --- Line noise (Zapline-plus) ---------------------------------------------
LINE_FREQS = (50.0, 100.0)  # Hz, mains (Australia) + harmonic below Nyquist

# --- ICA (step 02) ---------------------------------------------------------
ICA_FIT_BAND = (1.0, 100.0)  # Hz, band-pass of the copy the ICA is fitted on
ICA_DECIM = 3                # fit on every 3rd sample (faster, still >> 30 x 61^2 samples)
ICLABEL_THRESHOLD = 0.8      # remove components that are not brain/other above this

# --- Epoching (step 03) ----------------------------------------------------
EPOCH_TMIN = -0.2   # s, relative to the start of the decision screen
EPOCH_TMAX = 5.0    # s, end of the feedback screen
# phase: (start, stop) in s relative to the decision screen, and the baseline
# window of that phase (last 200 ms before the phase, same as the authors)
PHASES = {
    "decision": {"window": (0.0, 2.0), "baseline": (-0.2, 0.0)},
    "response": {"window": (2.0, 4.0), "baseline": (1.8, 2.0)},
    "feedback": {"window": (4.0, 5.0), "baseline": (3.8, 4.0)},
}
BIN_WIDTH = 0.25        # s, time bins for decoding (8 + 8 + 4 = 20 bins)
BIN_STAT = "median"     # "median" (ours) or "mean" (authors), per bin and baseline
TRIALS_PER_BLOCK = 40
DROP_FIRST_TRIAL_OF_BLOCK = True  # same as the authors: no previous game in the block
# The baseline is NOT subtracted here. Its value is stored per trial, channel and
# phase; the baseline regression happens in the decoding, fitted on the training
# folds only (no information from the test trials).

# --- Decoding (step 04) ----------------------------------------------------
BASELINE_MODE = "regression"  # "regression" (ours), "subtract" (authors), "none"
N_FOLDS = 10                  # cross-validation folds (like the authors)
PSEUDO_TRIAL_SIZE = 4         # trials averaged per pseudo-trial (like the authors)
DECODING_REPEATS = 10         # repetitions with new random folds / pseudo-trials
LDA_SHRINKAGE = 0.01          # regularisation of the LDA (like the authors)

# --- Report ----------------------------------------------------------------
REPORT_N_SEGMENTS = 3          # time series segments per step
REPORT_SEGMENT_DURATION = 10.0  # s
REPORT_EEG_SCALE = 100e-6      # V per channel spacing in time series plots
REPORT_DISPLAY_HIGHPASS = 0.1  # Hz, display only (data are not filtered)
