# EEG-Course-WS26

Reconstruction of **Moerel et al. (2025)**, *Neural decoding of competitive decision-making in Rock-Paper-Scissors*, Social Cognitive and Affective Neuroscience, nsaf101. doi: [10.1093/scan/nsaf101](https://doi.org/10.1093/scan/nsaf101)

- Data: OpenNeuro [ds006761](https://doi.org/10.18112/openneuro.ds006761.v1.0.0) (BIDS, ~80 GB)
- Authors' code: OSF [YJXKN](https://doi.org/10.17605/OSF.IO/YJXKN)

## Setup

We use [uv](https://docs.astral.sh/uv/) for the Python environment. `uv.lock` pins
the exact package versions, so everyone works with the same environment.

```powershell
# once, only if uv is not installed yet (check with: uv --version)
pip install uv

uv sync                 # creates .venv with Python 3.14 + all packages from uv.lock
```

Once after cloning, strip notebook outputs automatically on commit (keeps local paths and large images out of the repo):

```powershell
uv run nbstripout --install
```

In VS Code select `.venv` as interpreter / notebook kernel.
Run scripts with `uv run python scripts/<script>.py`.
Add packages with `uv add <package>` (updates `pyproject.toml` and `uv.lock` - commit both).

Download the data into `data/ds006761` (the folder is ignored by git):

```powershell
uv run openneuro-py download --dataset ds006761 --target-dir data/ds006761
```

To keep the data somewhere else, set the environment variable `RPS_DATA_DIR`
to the folder that contains `ds006761/`.

## Structure: what goes where

The code is split by **what it does**, not by topic:

| Folder | Contains | How it is used |
| --- | --- | --- |
| `src/rps_eeg/` | **Building blocks**: functions only (load a pair, run Zapline, fit ICA, decode ...). Nothing runs on import. | imported by scripts and notebooks |
| `scripts/` | **Pipeline steps**: one numbered file per step that runs the functions over all pairs/players and saves the results to `data/derivatives/` | run from the terminal: `uv run python scripts/01_preprocess.py` |
| `notebooks/` | **Looking at things**: explore one player, sanity checks, figures for the slides. Loads results from `data/derivatives/`. | interactive (VS Code / Jupyter) |
| `figures/` | Figures for the milestone slides | saved from notebooks |
| `data/` | Raw data (`ds006761/`) and our results (`derivatives/`) | not in git |

Flow:

```
src/rps_eeg (functions)  ->  scripts/0X_*.py (run on all players)  ->  data/derivatives/  ->  notebooks (plots)
```

**Where do I put my code?**

- A new processing step (e.g. a filter, ICA, decoding)? Write a **function** in the matching module in `src/rps_eeg/`.
- Want to run it on all 62 players? Call the function in a **script** in `scripts/`.
- Want to try something on one player or make a plot? Use a **notebook** and import the function.
- Copy-pasting code between notebooks? Move it into `src/rps_eeg/` instead.

Modules in `src/rps_eeg/`:

- `config.py` - all parameters of the pipeline
- `paths.py` - all file paths and the list of pairs
- `loading.py` - load a pair, select a player, add phase annotations
- `preprocessing.py` - step 01: bad channels, resampling, Zapline, log and report
- `ica.py` - step 02: average reference, ICA, ICLabel; `load_cleaned()` for later steps
- `epoching.py` - step 03: epochs, labels, time bins, baseline values; `load_features()` for decoding
- `decoding.py` - decoding
- `stats.py` - statistics

## Notes on the dataset

- Each `sub-XX` is one **pair**; the BDF file contains both players (143 channels).
- **Player numbering is swapped** in the EEG file: player 1 = channels `2-*`,
  player 2 = channels `1-*` (see authors' `step1_preprocessing.m`).
- `events.tsv`: one row per game (onset of decision screen). Phases:
  decision 0–2 s, response 2–4 s, feedback 4–5 s.
