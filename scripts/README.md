# scripts/ - pipeline steps

One numbered script per pipeline step. Each script loops over all pairs and
players, calls functions from `src/rps_eeg/` and saves its output to
`data/derivatives/`. The next script reads from there.

Run from the repo root:

```powershell
uv run python scripts/01_preprocess.py                         # all pairs, both players
uv run python scripts/01_preprocess.py --pairs 1 --players 2   # one player
uv run python scripts/01_preprocess.py --help                  # all options
uv run python scripts/02_ica.py                                # after step 01
```

Players that are already done are skipped; add `--overwrite` to recompute.

For a quick test on one player (steps 01 + 02, always recomputed):

```powershell
uv run python scripts/01_preprocess_sub01.py   # set PAIR / PLAYERS in the file
```

Steps:

| Script | Step |
| --- | --- |
| `01_preprocess.py` | bad channels, interpolation, resampling, Zapline -> continuous data (256 Hz), log, report |
| `02_ica.py` | average reference, ICA, ICLabel -> ICA file (incl. removed components), log, report |
| `03_epoch.py` | epochs, baseline, time bins (planned) |
| `04_decode.py` | decoding per player (planned) |
| `05_stats.py` | group statistics (planned) |

From step 03 on, load the cleaned data with `rps_eeg.ica.load_cleaned(pair, player)`
(step-01 data + average reference + saved ICA).

No plotting here - figures belong in `notebooks/`.
