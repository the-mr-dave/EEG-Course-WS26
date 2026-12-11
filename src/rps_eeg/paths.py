"""Central place for all file paths.

By default the data is expected inside the repo (ignored by git):

    EEG-Course-WS26/
    └── data/
        ├── ds006761/      raw BIDS dataset from OpenNeuro
        └── derivatives/   our own intermediate results

Set the environment variable RPS_DATA_DIR to use a different location.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root

DATA_ROOT = Path(os.environ.get("RPS_DATA_DIR", ROOT / "data"))
BIDS_DIR = DATA_ROOT / "ds006761"
DERIV_DIR = DATA_ROOT / "derivatives"
FIG_DIR = ROOT / "figures"

# Pairs in the dataset (10, 23 and 24 were excluded by the authors)
PAIR_IDS = [*range(1, 10), *range(11, 23), *range(25, 35)]


def sub_label(pair: int) -> str:
    """1 -> 'sub-01'"""
    return f"sub-{pair:02d}"


def eeg_file(pair: int) -> Path:
    s = sub_label(pair)
    return BIDS_DIR / s / "eeg" / f"{s}_task-RPS_eeg.bdf"


def events_file(pair: int) -> Path:
    s = sub_label(pair)
    return BIDS_DIR / s / "eeg" / f"{s}_task-RPS_events.tsv"


def participants_file() -> Path:
    return BIDS_DIR / "participants.tsv"

def deriv_dir(pair: int) -> Path:
    """Folder for the preprocessing outputs of one pair."""
    return DERIV_DIR / "preprocessing" / sub_label(pair)


def _player_stem(pair: int, player: int) -> str:
    return f"{sub_label(pair)}_player-{player}"


def preproc_file(pair: int, player: int) -> Path:
    """Preprocessed continuous data (256 Hz)."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_preproc-raw.fif"


def log_file(pair: int, player: int) -> Path:
    """JSON log: bad channels, Zapline summary, config, versions, runtime."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_preproc-log.json"


def report_file(pair: int, player: int) -> Path:
    """HTML report with the plots of each preprocessing step."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_report.html"


def ica_file(pair: int, player: int) -> Path:
    """Fitted ICA incl. the components marked for removal (step 02)."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_ica.fif"


def ica_log_file(pair: int, player: int) -> Path:
    """JSON log of the ICA step: ICLabel results, removed components."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_ica-log.json"


def ica_report_file(pair: int, player: int) -> Path:
    """HTML report of the ICA step."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_ica-report.html"


def features_file(pair: int, player: int) -> Path:
    """Binned data for decoding (step 03): X, baseline values, bin times."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_features.npz"


def labels_file(pair: int, player: int) -> Path:
    """One row per trial of the features file: choices, outcome, previous game."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_labels.tsv"


def epoch_log_file(pair: int, player: int) -> Path:
    """JSON log of the epoching step."""
    return deriv_dir(pair) / f"{_player_stem(pair, player)}_epoch-log.json"
