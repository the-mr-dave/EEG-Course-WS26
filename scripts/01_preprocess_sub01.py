"""Quick test: preprocessing (01) + ICA (02) + epoching (03) for ONE player.

Always recomputes (overwrite), so changes to the code can be checked quickly.
Change PAIR / PLAYERS below. For all pairs use the numbered scripts.

Run from the repo root:
    uv run python scripts/01_preprocess_sub01.py
"""
from rps_eeg.epoching import epoch_pair
from rps_eeg.ica import ica_pair
from rps_eeg.preprocessing import preprocess_pair

PAIR = 1        # pair number 1 = sub-01, 2 = sub-02, ...
PLAYERS = (2,)  # (1, 2) for both players

if __name__ == "__main__":
    preprocess_pair(PAIR, players=PLAYERS, overwrite=True)
    ica_pair(PAIR, players=PLAYERS, overwrite=True)
    epoch_pair(PAIR, players=PLAYERS, overwrite=True)
