"""Loading raw data, selecting one player and adding task annotations."""
import mne
import numpy as np
import pandas as pd

from . import config, paths

# IMPORTANT: player numbering in the EEG file is swapped relative to the
# behavioural data (events.tsv) and participants.tsv.
# Source: authors' step1_preprocessing.m (OSF):
#   Player 1 -> channels "2-A1".."2-B32"
#   Player 2 -> channels "1-A1".."1-B32"
PLAYER_PREFIX = {1: "2-", 2: "1-"}

# Fixed phase timing of each game (seconds, relative to game onset)
PHASES = {
    "decision": (0.0, 2.0),
    "response": (2.0, 2.0),
    "feedback": (4.0, 1.0),
}


def load_pair_raw(pair: int, preload: bool = False) -> mne.io.Raw:
    """Load the raw BDF file of one pair (both players, 143 channels)."""
    return mne.io.read_raw_bdf(paths.eeg_file(pair), preload=preload)


def pick_player(raw: mne.io.Raw, player: int) -> mne.io.Raw:
    """Return a copy with the 64 EEG channels of one player + 'Status'.

    Channels are renamed from BioSemi labels (A1..B32) to 10-20 labels and
    the standard biosemi64 montage is set.
    """
    prefix = PLAYER_PREFIX[player]
    eeg_chs = [f"{prefix}{b}{i}" for b in "AB" for i in range(1, 33)]
    raw_player = raw.copy().pick(eeg_chs + ["Status"])

    montage = mne.channels.make_standard_montage("biosemi64")
    raw_player.rename_channels(dict(zip(eeg_chs, montage.ch_names)))
    raw_player.set_montage(montage)
    return raw_player


def load_events(pair: int) -> pd.DataFrame:
    """One row per game: onset, responses of both players, outcome."""
    return pd.read_csv(paths.events_file(pair), sep="\t")


def add_phase_annotations(raw: mne.io.Raw, events: pd.DataFrame) -> mne.io.Raw:
    """Mark decision / response / feedback phases as annotations (in place)."""
    onsets, durations, labels = [], [], []
    for name, (offset, duration) in PHASES.items():
        onsets.append(events["onset"].to_numpy() + offset)
        durations.append(np.full(len(events), duration))
        labels += [name] * len(events)

    raw.set_annotations(
        mne.Annotations(np.concatenate(onsets), np.concatenate(durations), labels)
    )
    return raw


def add_pause_annotations(
    raw: mne.io.Raw,
    events: pd.DataFrame,
    min_gap: float = config.PAUSE_MIN_GAP,
    game_duration: float = config.GAME_DURATION,
) -> mne.io.Raw:
    """Mark the time without games as ``BAD_pause`` (in place).

        Marks the time before the first game, the pauses between the blocks
        (gap between two game onsets > ``min_gap``) and the time after the last
        game. MNE skips ``BAD_`` segments by default, e.g. in ``compute_psd``
        and when fitting an ICA. The data are not changed.

        Args:
            raw: Raw data with the same time axis as ``events.tsv``.
            events: One row per game (``load_events``).
            min_gap: Minimum gap in seconds between two game onsets that
                counts as a pause.
            game_duration: Length of one game in seconds.

        Returns:
            The same ``raw`` object.
        """
    onsets = np.sort(events["onset"].to_numpy())
    ends = onsets + game_duration
    pauses = [(0.0, onsets[0])]
    gaps = np.flatnonzero(np.diff(onsets) > min_gap)
    pauses += [(ends[i], onsets[i + 1]) for i in gaps]
    pauses.append((ends[-1], raw.times[-1]))

    for start, stop in pauses:
        if stop > start:
            raw.annotations.append(start, stop - start, "BAD_pause")
    return raw


def authors_bad_channels(pair: int, player: int) -> list[str]:
    """Channels the authors interpolated for this player (participants.tsv)."""
    df = pd.read_csv(paths.participants_file(), sep="\t")
    row = df.loc[df["participant_id"] == paths.sub_label(pair)].iloc[0]
    value = row[f"player{player}_pre_processing_channels_fixed"]
    if pd.isna(value) or not str(value).strip():
        return []
    return [ch.strip() for ch in str(value).split(",")]
