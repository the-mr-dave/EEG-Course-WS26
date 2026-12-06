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
RESULTS_DIR = ROOT / "results"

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
    return DERIV_DIR / "preprocessing" / sub_label(pair)


def preproc_file(pair: int, player: int) -> Path:
    return deriv_dir(pair) / f"{sub_label(pair)}_player-{player}_preproc-raw.fif"

def report_file(pair: int) -> Path:
    return deriv_dir(pair) / f"{sub_label(pair)}_report.html"

def bad_channels_file(pair: int, player: int) -> Path:
    return RESULTS_DIR / "bad_channels" / f"{sub_label(pair)}_player-{player}.json"