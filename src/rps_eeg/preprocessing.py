"""Our preprocessing pipeline (Milestone 3).

Steps per player, in this order (see pipeline table):
1. bad channel detection (pyprep, on a 256 Hz copy) + interpolation (2048 Hz)
2. resampling 2048 -> 256 Hz (same order as the authors: after interpolation)
3. line noise removal (Zapline-plus, 50 + 100 Hz)
4. average reference + artefact removal (ICA) - see ica.py (step 02)
5. epoching, binning, baseline values         - see epoching.py (step 03)

All parameters come from ``config.py``. Every run writes a JSON log per player
(``paths.log_file``) and an HTML report (``paths.report_file``).
"""
import json
import subprocess
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import mne
import numpy as np
from matplotlib import pyplot as plt
from pyprep import NoisyChannels
from pyzaplineplus import zapline_plus

from . import config, loading, paths


# --- Steps -----------------------------------------------------------------

def bad_channel_detection(
    raw: mne.io.Raw,
    sfreq: float | None = config.BADS_DETECTION_SFREQ,
    ransac: bool = config.PYPREP_RANSAC,
    random_state: int = config.RANDOM_STATE,
    return_details: bool = False,
):
    """Detect bad channels using pyprep.

        Runs all pyprep criteria (NaN/flat, deviation, high-frequency noise,
        correlation, dropout, RANSAC) on a copy of the EEG channels. The copy is
        resampled to ``sfreq`` first, which makes the detection about 8x faster
        than at 2048 Hz. ``BAD_`` annotations (e.g. pauses) are left out. The
        input is not modified and the channels are not marked as bad here.

        Args:
            raw: Preloaded raw data of ONE player with a montage set. Only EEG
                channels are checked.
            sfreq: Sampling frequency of the copy used for detection. ``None``
                uses the original sampling frequency.
            ransac: Whether to run the RANSAC criterion.
            random_state: Seed for RANSAC, so repeated runs give the same result.
            return_details: If True, also return the bad channels per criterion.

        Returns:
            Names of all channels flagged as bad by at least one criterion. With
            ``return_details=True`` a tuple ``(bads, bads_by_criterion)``.
        """
    raw_check = raw.copy().pick("eeg").load_data()  # works for lazy raw too
    if sfreq is not None and raw_check.info["sfreq"] > sfreq:
        raw_check.resample(sfreq, method=config.RESAMPLE_METHOD)

    noisy_channels = NoisyChannels(
        raw_check, random_state=random_state, reject_by_annotation="omit"
    )
    noisy_channels.find_all_bads(ransac=ransac)
    bads = noisy_channels.get_bads()

    if return_details:
        by_criterion = {
            name: list(chs)
            for name, chs in noisy_channels.get_bads(as_dict=True).items()
            if chs
        }
        return bads, by_criterion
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
    raw.info["bads"] = list(bads)
    if bads:
        raw.interpolate_bads(reset_bads=True)
    return raw


def resample(raw: mne.io.Raw, sfreq: float = config.TARGET_SFREQ) -> mne.io.Raw:
    """Resample the continuous data (default 2048 -> 256 Hz).

        Uses the polyphase method with an anti-aliasing low-pass filter. This is
        the same approach as MATLAB's ``resample``, which the authors used via
        FieldTrip's ``ft_resampledata``. Annotations are kept (they are in
        seconds). The Status channel is only subsampled, not filtered.

        Differences to the authors: they resampled epochs (-0.2 to 5 s), we
        resample the continuous recording (no edge effects at epoch borders).

        Args:
            raw: Preloaded raw data. Modified in place.
            sfreq: Target sampling frequency in Hz.

        Returns:
            The same ``raw`` object, resampled.
        """
    if raw.info["sfreq"] == sfreq:
        return raw
    raw.resample(sfreq, method=config.RESAMPLE_METHOD)
    return raw


def remove_line_noise(
    raw: mne.io.Raw, freqs=config.LINE_FREQS
) -> tuple[mne.io.Raw, dict]:
    """Remove power line noise with Zapline-plus (pyzaplineplus).

        Zapline (de Cheveigné 2020) finds the few spatial components that carry
        the line noise and removes only those, instead of cutting a notch into
        the spectrum. Zapline-plus (Klug & Kloosterman 2022) does this in chunks
        of the recording and chooses the number of removed components per chunk
        automatically.

        Run it after resampling: at 256 Hz only 50 and 100 Hz are left (150 and
        250 Hz are removed by the anti-aliasing filter), and it is much faster
        than at 2048 Hz. Only EEG channels are cleaned.

        Each frequency is cleaned in its own call: pyzaplineplus 0.1.0 keeps only
        the result of the last frequency when several are passed at once.
        meegkit's ``dss_line_iter`` is not used on purpose: it returns the
        uncleaned data when a single component already removes the peak.

        Args:
            raw: Preloaded raw data. Modified in place.
            freqs: Line noise frequencies in Hz.

        Returns:
            Tuple of the same ``raw`` object (cleaned) and a summary per
            frequency: ``n_remove`` (removed components per chunk), ``ratio_raw``
            and ``ratio_clean`` (power at the frequency relative to its
            neighbours, before and after; ~1 means no peak left).
        """
    sfreq = raw.info["sfreq"]
    summary = {}

    def _zapline(data):  # data: (n_channels, n_times)
        cleaned = data.T
        for freq in freqs:
            cleaned, _, analytics, _ = zapline_plus(
                cleaned, sfreq, noisefreqs=[freq], plotResults=False
            )
            for result in analytics.values():  # one entry for this frequency
                summary[f"{freq:g} Hz"] = {
                    "n_remove": [int(n) for n in result["n_remove_final"]],
                    "ratio_raw": round(float(result["ratio_noise_raw"]), 2),
                    "ratio_clean": round(float(result["ratio_noise_clean"]), 2),
                }
        return cleaned.T

    raw.apply_function(_zapline, picks="eeg", channel_wise=False)
    return raw, summary


# --- Plots for the report --------------------------------------------------

def plot_psd_comparison(raw_before, raw_after, title, fmax=np.inf):
    """Mean EEG power spectrum before and after a step, in one figure.

        Args:
            raw_before: Data before the step.
            raw_after: Data after the step.
            title: Figure title.
            fmax: Highest frequency to show. Default: up to Nyquist.

        Returns:
            Matplotlib figure.
        """
    fig, ax = plt.subplots(figsize=(8, 4))
    for raw, label in ((raw_before, "before"), (raw_after, "after")):
        psd = raw.compute_psd(picks="eeg", fmax=fmax, verbose=False)
        power_db = 10 * np.log10(psd.get_data().mean(axis=0) * 1e12)  # µV²/Hz
        ax.plot(psd.freqs, power_db, label=label)
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (dB re 1 µV²/Hz)", title=title)
    ax.legend()
    fig.tight_layout()
    return fig


def add_raw_plots(
    report,
    raw,
    title,
    tag,
    n_segments=config.REPORT_N_SEGMENTS,
    duration=config.REPORT_SEGMENT_DURATION,
    scale=config.REPORT_EEG_SCALE,
    highpass=config.REPORT_DISPLAY_HIGHPASS,
    pad=20.0,
):
    """Add stacked-channel plots of several raw segments to the report.

        The segments are spaced evenly over the whole recording. For display
        only, each segment (plus ``pad`` seconds around it) is copied, set to
        average reference and high-pass filtered, so that the unreferenced
        BioSemi data are readable. The data themselves are not changed.
        Channels in ``raw.info["bads"]`` are drawn in grey and left out of the
        average reference.

        Args:
            report: Report the figures are added to.
            raw: Raw data to plot.
            title: Section title in the report. The start time of each segment
                is appended, e.g. "player-1: Raw (120 s)". The time axis of the
                plot is relative to the copied segment (an absolute axis would
                hide the phase annotations).
            tag: Report tag used for filtering (e.g. "player-1").
            n_segments: Number of segments to plot.
            duration: Length of each segment in seconds.
            scale: EEG scaling in volts per channel spacing.
            highpass: Display high-pass in Hz.
            pad: Extra seconds copied around each segment for the display filter.
        """
    starts = np.linspace(0, raw.times[-1] - duration, n_segments)
    for start in starts:
        tmin = max(0.0, start - pad)
        tmax = min(raw.times[-1], start + duration + pad)
        segment = raw.copy().crop(tmin=tmin, tmax=tmax)
        segment.set_eeg_reference("average", verbose=False)
        fig = segment.plot(
            start=start - tmin,
            duration=duration,
            n_channels=len(segment.ch_names),
            scalings=dict(eeg=scale),
            highpass=highpass,
            show=False,
        )
        report.add_figure(
            fig,
            title=f"{title} ({start:.0f} s)",
            tags=(tag,),
            image_format="png",
        )
        plt.close(fig)


# --- Log -------------------------------------------------------------------

def _git_commit() -> str | None:
    """Short hash of the current commit, with '-dirty' for uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=paths.ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=paths.ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(package: str) -> str | None:
    """Installed version of a package, None if it is not installed."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def config_values() -> dict:
    """All values from config.py (upper-case names)."""
    return {
        name: value for name, value in vars(config).items() if name.isupper()
    }


def write_log(pair: int, player: int, log: dict, path=None) -> None:
    """Write the log of one player as JSON, with config, versions and git commit.

        ``path`` defaults to the step-01 log (``paths.log_file``).
        """
    log = {
        "pair": pair,
        "player": player,
        **log,
        "config": config_values(),
        "versions": {
            pkg: _version(pkg)
            for pkg in ("mne", "pyprep", "pyzaplineplus", "mne-icalabel", "python-picard", "numpy")
        },
        "git_commit": _git_commit(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    path = path or paths.log_file(pair, player)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")


# --- Pipeline --------------------------------------------------------------

def preprocess_player(
    raw: mne.io.Raw,
    report: mne.Report,
    tag: str,
    authors_bads: list[str] | None = None,
) -> tuple[mne.io.Raw, dict]:
    """Run the preprocessing steps for ONE player and document them.

        Current steps: bad channel detection (pyprep), interpolation, resampling
        to 256 Hz and Zapline-plus. Further steps (ICA, ...) follow the same
        pattern: run the step, add plots to the report, add results to the log.

        Args:
            raw: Preloaded raw data of one player (64 EEG channels + Status,
                montage set, annotations added). Modified in place.
            report: Report that collects the plots of this player.
            tag: Report tag, e.g. "player-1". Used in titles and for filtering.
            authors_bads: Channels interpolated by the dataset authors. Only
                shown in the report and log for comparison with pyprep, not
                used for the processing.

        Returns:
            Tuple of the preprocessed raw data (same object as ``raw``) and the
            log dict of this player.
        """
    log = {"authors_bads": authors_bads, "runtime_s": {}}
    report.add_raw(raw, title=f"{tag}: Raw", psd=True, butterfly=False, tags=(tag,))

    # 1. Bad channels (detection on a 256 Hz copy, see config)
    t0 = time.perf_counter()
    bads, bads_by_criterion = bad_channel_detection(raw, return_details=True)
    log["runtime_s"]["bad_channels"] = round(time.perf_counter() - t0, 1)
    log["bads_pyprep"] = bads
    log["bads_by_criterion"] = bads_by_criterion

    raw.info["bads"] = bads
    add_raw_plots(report, raw, f"{tag}: Raw mit bad channels", tag)
    fig = raw.plot_sensors(show_names=True, show=False)
    report.add_figure(
        fig,
        title=f"{tag}: Bad channels",
        caption=f"pyprep: {bads} {bads_by_criterion} | Autoren: {authors_bads}",
        tags=(tag,),
    )
    plt.close(fig)

    # 2. Interpolation (on the original 2048 Hz data)
    raw = interpolate_bads(raw, bads)
    log["interpolated"] = bads
    report.add_raw(
        raw, title=f"{tag}: Nach Interpolation", psd=True, butterfly=False, tags=(tag,)
    )
    add_raw_plots(report, raw, f"{tag}: Nach Interpolation", tag)

    # 3. Resampling (wie die Autoren: nach der Interpolation)
    t0 = time.perf_counter()
    raw = resample(raw)
    log["runtime_s"]["resampling"] = round(time.perf_counter() - t0, 1)
    log["sfreq"] = raw.info["sfreq"]

    # 4. Zapline-plus (50 + 100 Hz)
    raw_before = raw.copy()
    t0 = time.perf_counter()
    raw, zapline = remove_line_noise(raw)
    log["runtime_s"]["zapline"] = round(time.perf_counter() - t0, 1)
    log["zapline"] = zapline

    freqs = ", ".join(f"{f:g}" for f in config.LINE_FREQS)
    fig = plot_psd_comparison(raw_before, raw, f"{tag}: Zapline-plus ({freqs} Hz)")
    report.add_figure(fig, title=f"{tag}: Zapline", caption=str(zapline), tags=(tag,))
    plt.close(fig)
    del raw_before

    # 5. später: ICA, ... gleiches Muster
    return raw, log


def preprocess_pair(
    pair: int, players=(1, 2), save: bool = True, overwrite: bool = False
) -> dict[int, mne.io.Raw]:
    """Preprocess one pair and optionally save the results.

        Each player is processed completely separately and gets its own data
        file, log and report. Player numbers refer to the behavioural data
        (events.tsv); the swapped EEG channel prefixes are handled in
        ``loading.pick_player``.

        Args:
            pair: Pair number (see ``paths.PAIR_IDS``).
            players: Players to process, e.g. ``(1,)`` for only one of them.
            save: If True, write the preprocessed ``.fif`` file, the JSON log
                and the HTML report of each player to ``paths.deriv_dir(pair)``.
                If False, nothing is written.
            overwrite: If False, players whose ``.fif`` file already exists are
                skipped, so an interrupted run over all pairs can be resumed.

        Returns:
            Dict mapping player number to its preprocessed raw data (only the
            players processed in this call).
        """
    raw_pair = loading.load_pair_raw(pair)        # lazy, noch nichts im RAM
    events = loading.load_events(pair)

    results = {}
    for player in players:
        if save and not overwrite and paths.preproc_file(pair, player).exists():
            print(f"{paths.sub_label(pair)} player-{player}: exists, skipped")
            continue

        t_start = time.perf_counter()
        tag = f"player-{player}"
        report = mne.Report(title=f"{paths.sub_label(pair)} {tag}")

        raw = loading.pick_player(raw_pair, player).load_data()   # nur 65 Kanäle laden
        raw = loading.add_phase_annotations(raw, events)
        raw = loading.add_pause_annotations(raw, events)

        raw, log = preprocess_player(
            raw,
            report,
            tag=tag,
            authors_bads=loading.authors_bad_channels(pair, player),
        )
        log["runtime_s"]["total"] = round(time.perf_counter() - t_start, 1)
        results[player] = raw

        if save:
            paths.deriv_dir(pair).mkdir(parents=True, exist_ok=True)
            raw.save(paths.preproc_file(pair, player), overwrite=True)
            report.save(
                paths.report_file(pair, player), overwrite=True, open_browser=False
            )
            write_log(pair, player, log)
    return results
