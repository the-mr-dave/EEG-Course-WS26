"""Step 02: ICA artefact removal for all pairs and players.

Needs the output of step 01. For each player: average reference, extended
Infomax ICA on a 1-100 Hz copy, ICLabel classification, selection of the
components to remove. Writes to data/derivatives/preprocessing/sub-XX/:
the ICA (.fif, incl. the selection), a JSON log and an HTML report.

The cleaned data are not saved again; later steps use
``rps_eeg.ica.load_cleaned(pair, player)``.

Players that are already done are skipped. Use --overwrite to recompute.

Examples (from the repo root):
    uv run python scripts/02_ica.py                         # everything
    uv run python scripts/02_ica.py --pairs 1 --players 2   # one player
"""
import argparse
import traceback

import mne

from rps_eeg import paths
from rps_eeg.ica import ica_pair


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
            ica_pair(pair, players=args.players, overwrite=args.overwrite)
        except Exception:  # keep going with the next pair, report at the end
            traceback.print_exc()
            failed.append(pair)

    print("Done." if not failed else f"Failed pairs: {failed}")


if __name__ == "__main__":
    main()
