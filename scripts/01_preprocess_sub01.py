"""Quick test: preprocessing (step 01) + ICA (step 02) for ONE player.

Always recomputes (overwrite), so changes to the code can be checked quickly.
Change PAIR / PLAYERS below. For all pairs use 01_preprocess.py and 02_ica.py.

Run from the repo root:
    uv run python scripts/01_preprocess_sub01.py
"""
from rps_eeg.ica import ica_pair
from rps_eeg.preprocessing import preprocess_pair

PAIR = 1        # pair number 1 = sub-01, 2 = sub-02, ...
PLAYERS = (2,)  # (1, 2) for both players

if __name__ == "__main__":
    preprocess_pair(PAIR, players=PLAYERS, overwrite=True)
    ica_pair(PAIR, players=PLAYERS, overwrite=True)
