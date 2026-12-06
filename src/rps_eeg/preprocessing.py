"""Our preprocessing pipeline (Milestone 3).

Planned steps (see pipeline table):
- bad channel detection + interpolation
- line noise removal (Zapline)
- artefact removal (ICA)
- epoching, binning, baseline handling
for one person
"""
import json

import mne
import numpy as np
import pyprep
from matplotlib import pyplot as plt

from . import paths, loading


def bad_channel_detection(raw: mne.io.Raw):
    """Detect bad channels using pyprep.

        Runs all pyprep criteria (NaN/flat, deviation, high-frequency noise,
        correlation, dropout, RANSAC). The input is not modified, the channels
        are not marked as bad here.

        Args:
            raw: Preloaded raw data of ONE player with a montage set. Only EEG
                channels are checked.

        Returns:
            Names of all channels flagged as bad by at least one criterion.
        """
    from pyprep import NoisyChannels

    noisy_channels = NoisyChannels(raw)
    noisy_channels.find_all_bads()
    bads = noisy_channels.get_bads()

    return bads


def interpolate_bads(raw: mne.io.Raw, bads: list[str]):
    """Interpolate bad channels.

        Uses spherical spline interpolation based on the channel positions, so a
        montage must be set. Afterwards ``raw.info["bads"]`` is cleared.

        Args:
            raw: Preloaded raw data with a montage set. Modified in place.
            bads: Names of the channels to interpolate.

        Returns:
            The same ``raw`` object with the bad channels interpolated.
        """

    raw.info["bads"] = bads
    raw.interpolate_bads(reset_bads=True)
    return raw

def add_raw_plots(report, raw, title, tag, n_segments=3, duration=10, scale=100e-6):
    """Add stacked-channel plots of several raw segments to the report.

        The segments are spaced evenly over the whole recording. Channels in
        ``raw.info["bads"]`` are drawn in grey.

        Args:
            report: Report the figures are added to.
            raw: Raw data to plot.
            title: Section title in the report. The start time of each segment
                is appended, e.g. "player-1: Raw (120 s)".
            tag: Report tag used for filtering (e.g. "player-1").
            n_segments: Number of segments to plot.
            duration: Length of each segment in seconds.
            scale: EEG scaling in volts per channel spacing. 100e-6 suits
                highpass-filtered data; unfiltered BioSemi data with DC offsets
                stays unreadable.
        """
    starts = np.linspace(0, raw.times[-1] - duration, n_segments)
    for start in starts:
        fig = raw.plot(
            start=start,
            duration=duration,
            n_channels=len(raw.ch_names),
            scalings=dict(eeg=scale),
            show=False,
        )
        report.add_figure(
            fig,
            title=f"{title} ({start:.0f} s)",
            tags=(tag,),
            image_format="png",
        )
        plt.close(fig)

def preprocess_player(
    raw: mne.io.Raw,
    report: mne.Report,
    tag: str,
    authors_bads: list[str] | None = None,
) -> mne.io.Raw:
    """Run the preprocessing steps for ONE player and document them in the report.

        Current steps: bad channel detection (pyprep) and interpolation. Further
        steps (Zapline, ICA, ...) follow the same pattern: run the step, then
        add plots to the report.

        Args:
            raw: Preloaded raw data of one player (64 EEG channels + Status,
                montage set). Modified in place.
            report: Report that collects the plots of this pair.
            tag: Report tag, e.g. "player-1". Used in titles and for filtering.
            authors_bads: Channels interpolated by the dataset authors. Only
                shown in the report caption for comparison with pyprep, not
                used for the processing.

        Returns:
            The preprocessed raw data (same object as ``raw``).
        """
    report.add_raw(raw, title=f"{tag}: Raw", psd=True, tags=(tag,))


    # 1. Bad channels
    bads = bad_channel_detection(raw)
    raw.info["bads"] = bads
    add_raw_plots(report, raw, f"{tag}: Raw mit bad channels", tag)
    fig = raw.plot_sensors(show_names=True, show=False)
    report.add_figure(
        fig,
        title=f"{tag}: Bad channels",
        caption=f"pyprep: {bads} | Autoren: {authors_bads}",
        tags=(tag,),
    )
    plt.close(fig)

    # 2. Interpolation
    raw = interpolate_bads(raw, bads)
    report.add_raw(raw, title=f"{tag}: Nach Interpolation", psd=True, tags=(tag,))

    add_raw_plots(report, raw, f"{tag}: Nach Interpolation", tag)
    # 3. später: Zapline, ICA, ... gleiches Muster
    return raw

def preprocess_pair(pair: int, players=(1, 2), save: bool = True) -> dict[int, mne.io.Raw]:
    """Preprocess one pair and optionally save the results.

        Each player is processed completely separately. Player numbers refer to
        the behavioural data (events.tsv); the swapped EEG channel prefixes are
        handled in ``loading.pick_player``.

        Args:
            pair: Pair number (see ``paths.PAIR_IDS``).
            players: Players to process, e.g. ``(1,)`` for only one of them.
            save: If True, write the preprocessed ``.fif`` file of each player
                and the HTML report to ``paths.deriv_dir(pair)``. If False,
                nothing is written, including the report.

        Returns:
            Dict mapping player number to its preprocessed raw data.
        """
    raw_pair = loading.load_pair_raw(pair)        # lazy, noch nichts im RAM
    events = loading.load_events(pair)
    report = mne.Report(title=paths.sub_label(pair))

    results = {}
    for player in players:
        raw = loading.pick_player(raw_pair, player).load_data()   # nur 65 Kanäle laden
        raw = loading.add_phase_annotations(raw, events)
        results[player] = preprocess_player(
            raw,
            report,
            tag=f"player-{player}",
            authors_bads=loading.authors_bad_channels(pair, player),
        )

    if save:
        paths.deriv_dir(pair).mkdir(parents=True, exist_ok=True)
        for player, raw in results.items():
            raw.save(paths.preproc_file(pair, player), overwrite=True)
        report.save(paths.report_file(pair), overwrite=True, open_browser=False)
    return results