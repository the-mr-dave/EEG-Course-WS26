# scripts/ - pipeline steps

One numbered script per pipeline step. Each script loops over all pairs and
players, calls functions from `src/rps_eeg/` and saves its output to
`data/derivatives/`. The next script reads from there.

Run from the repo root:

```powershell
uv run python scripts/01_preprocess.py
```

Planned:

| Script | Step |
| --- | --- |
| `01_preprocess.py` | resample, Zapline, bad channels, ICA -> cleaned continuous data |
| `02_epoch.py` | epochs, baseline, time bins |
| `03_decode.py` | decoding per player |
| `04_stats.py` | group statistics |

No plotting here - figures belong in `notebooks/`.

For subject 01: run 01_preprocess_sub_01.py should be expanded for all subject later on. 