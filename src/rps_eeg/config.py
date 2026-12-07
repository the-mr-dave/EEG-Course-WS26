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

# --- Report ----------------------------------------------------------------
REPORT_N_SEGMENTS = 3          # time series segments per step
REPORT_SEGMENT_DURATION = 10.0  # s
REPORT_EEG_SCALE = 100e-6      # V per channel spacing in time series plots
REPORT_DISPLAY_HIGHPASS = 0.1  # Hz, display only (data are not filtered)
