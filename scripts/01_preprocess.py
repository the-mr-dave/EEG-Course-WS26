"""Step 01: preprocessing of all pairs and players.

Runs ``preprocess_pair`` (bad channels, interpolation, resampling, Zapline-plus)
and writes per player to data/derivatives/preprocessing/sub-XX/:
the cleaned data (.fif), a JSON log and an HTML report.

Players that are already done are skipped, so an interrupted run can simply be
started again. Use --overwrite to recompute.

Examples (from the repo root):
    uv run python scripts/01_preprocess.py                         # everything
    uv run python scripts/01_preprocess.py --pairs 1 --players 2   # one player
    uv run python scripts/01_preprocess.py --pairs 1 2 3 --overwrite
"""
import argparse
import traceback

import mne

from rps_eeg import paths
from rps_eeg.preprocessing import preprocess_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=int, nargs="+", default=paths.PAIR_IDS,
                        help="pair numbers (default: all)")
    parser.add_argument("--players", type=int, nargs="+", default=[1, 2],
                        choices=[1, 2], help="players (default: 1 2)")
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute players that are already done")
    args = parser.parse_args()

    mne.set_log_level("WARNING")  # less console output
    failed = []
    for pair in args.pairs:
        print(f"=== {paths.sub_label(pair)} ===", flush=True)
        try:
            preprocess_pair(pair, players=args.players, overwrite=args.overwrite)
        except Exception:  # keep going with the next pair, report at the end
            traceback.print_exc()
            failed.append(pair)

    print("Done." if not failed else f"Failed pairs: {failed}")


if __name__ == "__main__":
    main()
