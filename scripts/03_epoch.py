"""Step 03: epochs and time bins for all pairs and players.

Needs the output of steps 01 and 02. For each player: cleaned data
(``ica.load_cleaned``), epochs -0.2 to 5 s around each decision screen, labels
from the player's point of view, first game of each block dropped, 20 bins of
250 ms (median) plus the baseline value of each phase. Writes to
data/derivatives/preprocessing/sub-XX/: features (.npz), labels (.tsv), log.

Load the result with ``rps_eeg.epoching.load_features(pair, player)``.

Players that are already done are skipped. Use --overwrite to recompute.

Examples (from the repo root):
    uv run python scripts/03_epoch.py                         # everything
    uv run python scripts/03_epoch.py --pairs 1 --players 2   # one player
"""
import argparse
import traceback

import mne

from rps_eeg import paths
from rps_eeg.epoching import epoch_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=int, nargs="+", default=paths.PAIR_IDS,
                        help="pair numbers (default: all)")
    parser.add_argument("--players", type=int, nargs="+", default=[1, 2],
                        choices=[1, 2], help="players (default: 1 2)")
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute players that are already done")
    args = parser.parse_args()

    mne.set_log_level("WARNING")
    failed = []
    for pair in args.pairs:
        print(f"=== {paths.sub_label(pair)} ===", flush=True)
        try:
            epoch_pair(pair, players=args.players, overwrite=args.overwrite)
        except Exception:  # keep going with the next pair, report at the end
            traceback.print_exc()
            failed.append(pair)

    print("Done." if not failed else f"Failed pairs: {failed}")


if __name__ == "__main__":
    main()
