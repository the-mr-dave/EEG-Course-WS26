# scripts/run_preprocessing.py
from rps_eeg import paths
from rps_eeg.preprocessing import preprocess_pair

#change to players=(1,2) to preprocess both players
#pair number 1 is subject 01, pair number 2 is subject 02, etc.
preprocess_pair(pair=1, players=(2,), save=True)