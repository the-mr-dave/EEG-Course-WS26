# EEG-Course-WS26

Reconstruction of **Moerel et al. (2025)**, *Neural decoding of competitive decision-making in Rock-Paper-Scissors*, Social Cognitive and Affective Neuroscience, nsaf101. doi: [10.1093/scan/nsaf101](https://doi.org/10.1093/scan/nsaf101)

- Data: OpenNeuro [ds006761](https://doi.org/10.18112/openneuro.ds006761.v1.0.0) (BIDS, ~80 GB)
- Authors' code: OSF [YJXKN](https://doi.org/10.17605/OSF.IO/YJXKN)

## Setup

```powershell
python -m venv eeg-env
eeg-env\Scripts\activate
pip install -r requirements.txt
```

Download the data into `data/ds006761` (the folder is ignored by git):

```powershell
openneuro-py download --dataset ds006761 --target-dir data/ds006761
```

To keep the data somewhere else, set the environment variable `RPS_DATA_DIR`
to the folder that contains `ds006761/`.

## Structure

```
src/rps_eeg/      reusable functions (import in notebooks/scripts)
  paths.py          all file paths
  loading.py        load pair, select player, phase annotations
  preprocessing.py  our preprocessing pipeline
  decoding.py       decoding
  stats.py          statistics
notebooks/        exploration and plots
scripts/          batch runs over all pairs
figures/          figures for the milestone slides
data/             raw data + derivatives (not in git)
```

## Notes on the dataset

- Each `sub-XX` is one **pair**; the BDF file contains both players (143 channels).
- **Player numbering is swapped** in the EEG file: player 1 = channels `2-*`,
  player 2 = channels `1-*` (see authors' `step1_preprocessing.m`).
- `events.tsv`: one row per game (onset of decision screen). Phases:
  decision 0–2 s, response 2–4 s, feedback 4–5 s.
