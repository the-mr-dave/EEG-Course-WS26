# src/ - building blocks

`src/rps_eeg/` is our Python package. It only contains **functions** that the
pipeline steps in `scripts/` and the notebooks in `notebooks/` import.
`uv sync` installs it, so it can be imported from anywhere in the repo:

```python
from rps_eeg.loading import load_pair_raw, pick_player
```

| Module | Contains |
| --- | --- |
| `paths.py` | all file paths, list of pairs |
| `loading.py` | load a pair, select a player (channels are swapped, see main README), phase annotations |
| `preprocessing.py` | Zapline, bad channels, ICA |
| `decoding.py` | decoding |
| `stats.py` | statistics |

Rules:

- Functions only: nothing runs when a module is imported (no loading, no plotting at module level).
- One function per processing step, with a short docstring (what goes in, what comes out).
- No hard-coded paths: use `paths.py`.
- Code that is copied between notebooks belongs here.
