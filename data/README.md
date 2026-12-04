# data/ - not in git

Only this README is tracked. Everything else in this folder is ignored by git.

```
data/
├── ds006761/      raw BIDS dataset from OpenNeuro (~80 GB)
└── derivatives/   our results (cleaned data, ICA, decoding), written by scripts/
```

Download the raw data (from the repo root):

```powershell
uv run openneuro-py download --dataset ds006761 --target-dir data/ds006761
```
