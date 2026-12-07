"""ICA artefact removal (step 02, runs on the output of step 01).

Steps per player:
1. load the preprocessed data (256 Hz, interpolated, Zapline) from step 01
2. average reference
3. fit an extended Infomax ICA (Picard implementation) on a 1-100 Hz
   band-passed copy (pauses are left out, number of components = rank)
4. classify the components with ICLabel
5. mark components that are not brain/other with a probability above the
   threshold for removal and save the ICA (including that selection)

The cleaned data are not saved a second time: ``load_cleaned`` applies the
saved ICA to the step-01 data when they are needed. Changing which components
are removed therefore only needs the small ICA file, not a new fit.
"""
import json
import time

import mne
from matplotlib import pyplot as plt
from mne.preprocessing import ICA
from mne_icalabel import label_components

from . import config, paths
from .preprocessing import add_raw_plots, plot_psd_comparison, write_log

# Channels used as a stand-in for EOG (the dataset has no EOG electrodes)
EOG_PROXY_CHANNELS = ["Fp1", "Fp2"]


# --- Steps -----------------------------------------------------------------

def set_average_reference(raw: mne.io.Raw) -> mne.io.Raw:
    """Re-reference the EEG channels to their average (in place)."""
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def fit_ica(
    raw: mne.io.Raw,
    n_interpolated: int,
    band: tuple[float, float] = config.ICA_FIT_BAND,
    decim: int | None = config.ICA_DECIM,
    random_state: int = config.RANDOM_STATE,
) -> tuple[ICA, mne.io.Raw]:
    """Fit an extended Infomax ICA on a band-passed copy of the data.

        Uses the Picard algorithm with ``extended=True, ortho=False``, which
        finds the same solution as extended Infomax (what ICLabel expects) but
        converges much faster.

        The copy is filtered to ``band`` (1-100 Hz): the high-pass makes the
        ICA more stable and ICLabel expects exactly this band. The ICA is later
        applied to the data without this filter. ``BAD_`` annotations (pauses)
        are left out of the fit.

        The number of components equals the rank of the data: 64 channels minus
        the interpolated ones (they are combinations of their neighbours) minus
        1 for the average reference.

        Args:
            raw: Average-referenced data of one player (not band-passed).
            n_interpolated: Number of interpolated channels (from the step-01 log).
            band: Pass band of the copy the ICA is fitted on, in Hz.
            decim: Fit on every n-th sample only (faster). ``None`` uses all.
            random_state: Seed, so repeated runs give the same components.

        Returns:
            Tuple of the fitted ICA and the band-passed copy (needed for ICLabel
            and for the plots).
        """
    raw_fit = raw.copy().filter(l_freq=band[0], h_freq=band[1], verbose=False)
    n_eeg = len(mne.pick_types(raw.info, eeg=True))
    ica = ICA(
        n_components=n_eeg - n_interpolated - 1,
        method="picard",
        fit_params=dict(extended=True, ortho=False),  # = extended Infomax
        random_state=random_state,
        max_iter="auto",
    )
    ica.fit(raw_fit, picks="eeg", decim=decim, reject_by_annotation=True, verbose=False)
    return ica, raw_fit


def classify_components(
    raw_fit: mne.io.Raw, ica: ICA, threshold: float = config.ICLABEL_THRESHOLD
) -> tuple[list[dict], list[int]]:
    """Classify the components with ICLabel and choose which to remove.

        ICLabel classes: brain, muscle artifact, eye blink, heart beat,
        line noise, channel noise, other. A component is removed when its class
        is not brain/other and the probability is above ``threshold``.

        Args:
            raw_fit: The band-passed, average-referenced copy the ICA was fitted on.
            ica: The fitted ICA.
            threshold: Minimum ICLabel probability for removal.

        Returns:
            Tuple of one dict per component (index, label, probability) and the
            indices of the components to remove.
        """
    result = label_components(raw_fit, ica, method="iclabel")
    components = [
        {"index": i, "label": label, "proba": round(float(p), 3)}
        for i, (label, p) in enumerate(zip(result["labels"], result["y_pred_proba"]))
    ]
    exclude = [
        c["index"] for c in components
        if c["label"] not in ("brain", "other") and c["proba"] > threshold
    ]
    return components, exclude


def eog_proxy_components(raw_fit: mne.io.Raw, ica: ICA) -> list[int]:
    """Components that correlate with Fp1/Fp2 (second opinion for blinks).

        Only written to the log for comparison with ICLabel; not used to
        decide what is removed.
        """
    indices, _ = ica.find_bads_eog(raw_fit, ch_name=EOG_PROXY_CHANNELS, verbose=False)
    return [int(i) for i in indices]


def load_cleaned(pair: int, player: int) -> mne.io.Raw:
    """Step-01 data, average-referenced, with the saved ICA applied.

        Use this in the next steps (epoching, decoding) instead of the step-01
        file. The removed components are the ones stored in the ICA file
        (``ica.exclude``).
        """
    raw = mne.io.read_raw_fif(paths.preproc_file(pair, player), preload=True)
    set_average_reference(raw)
    ica = mne.preprocessing.read_ica(paths.ica_file(pair, player))
    return ica.apply(raw)


def _components_table(components: list[dict], exclude: list[int], eog_proxy: list[int]) -> str:
    """HTML table: ICLabel class and probability of every component."""
    rows = "".join(
        f"<tr{' style=\"background:#fdd\"' if c['index'] in exclude else ''}>"
        f"<td>{c['index']}</td><td>{c['label']}</td><td>{c['proba']:.2f}</td>"
        f"<td>{'removed' if c['index'] in exclude else ''}</td>"
        f"<td>{'yes' if c['index'] in eog_proxy else ''}</td></tr>"
        for c in components
    )
    return (
        f"<p>Removed {len(exclude)} of {len(components)} components: class not "
        f"brain/other and probability &gt; {config.ICLABEL_THRESHOLD}. "
        f"Fp1/Fp2 column: correlation with the frontal channels (not used).</p>"
        "<table class='table table-sm'><tr><th>IC</th><th>ICLabel</th>"
        "<th>Probability</th><th></th><th>Fp1/Fp2</th></tr>"
        f"{rows}</table>"
    )


# --- Pipeline --------------------------------------------------------------

def ica_player(pair: int, player: int, save: bool = True) -> tuple[ICA, dict]:
    """Run the ICA step for ONE player and document it.

        Reads the step-01 data and log, fits and classifies the ICA, adds plots
        to an HTML report and writes the ICA file, a JSON log and the report.

        Args:
            pair: Pair number.
            player: Player number (1 or 2).
            save: If True, write ICA file, log and report.

        Returns:
            Tuple of the fitted ICA (with ``exclude`` set) and the log dict.
        """
    t_start = time.perf_counter()
    tag = f"player-{player}"
    preproc_log = json.loads(paths.log_file(pair, player).read_text(encoding="utf-8"))
    n_interpolated = len(preproc_log["interpolated"])

    raw = mne.io.read_raw_fif(paths.preproc_file(pair, player), preload=True)
    set_average_reference(raw)

    t0 = time.perf_counter()
    ica, raw_fit = fit_ica(raw, n_interpolated)
    fit_time = round(time.perf_counter() - t0, 1)

    components, exclude = classify_components(raw_fit, ica)
    ica.exclude = exclude
    eog_proxy = eog_proxy_components(raw_fit, ica)

    removed = [c for c in components if c["index"] in exclude]
    log = {
        "n_interpolated": n_interpolated,
        "n_components": int(ica.n_components_),
        "excluded": exclude,
        "excluded_labels": {c["index"]: c["label"] for c in removed},
        "eog_proxy_components": eog_proxy,
        "components": components,
        "runtime_s": {"fit": fit_time},
    }

    # Report
    report = mne.Report(title=f"{paths.sub_label(pair)} {tag} ICA")
    # Properties (time course, spectrum, topography) for the removed
    # components plus the first 10 (largest variance) for a visual check
    picks = sorted(set(exclude) | set(range(min(10, ica.n_components_))))
    report.add_ica(
        ica,
        title=f"{tag}: ICA",
        inst=raw_fit,
        picks=picks,
        n_components=ica.n_components_,
        tags=(tag,),
    )
    report.add_html(
        _components_table(components, exclude, eog_proxy),
        title=f"{tag}: ICLabel",
        tags=(tag,),
    )
    cleaned = ica.apply(raw.copy())
    fig = plot_psd_comparison(raw, cleaned, f"{tag}: before/after ICA")
    report.add_figure(fig, title=f"{tag}: PSD before/after ICA", tags=(tag,))
    plt.close(fig)
    add_raw_plots(report, raw, f"{tag}: Before ICA", tag)
    add_raw_plots(report, cleaned, f"{tag}: After ICA", tag)

    log["runtime_s"]["total"] = round(time.perf_counter() - t_start, 1)

    if save:
        paths.deriv_dir(pair).mkdir(parents=True, exist_ok=True)
        ica.save(paths.ica_file(pair, player), overwrite=True)
        report.save(paths.ica_report_file(pair, player), overwrite=True, open_browser=False)
        write_log(pair, player, log, path=paths.ica_log_file(pair, player))
    return ica, log


def ica_pair(pair: int, players=(1, 2), overwrite: bool = False) -> None:
    """Run the ICA step for the players of one pair.

        Players without step-01 output are skipped with a message. Players whose
        ICA file already exists are skipped unless ``overwrite`` is True.
        """
    for player in players:
        label = f"{paths.sub_label(pair)} player-{player}"
        if not paths.preproc_file(pair, player).exists():
            print(f"{label}: no step-01 output, skipped")
            continue
        if not overwrite and paths.ica_file(pair, player).exists():
            print(f"{label}: ICA exists, skipped")
            continue
        _, log = ica_player(pair, player)
        print(f"{label}: removed {len(log['excluded'])} of {log['n_components']} "
              f"components {log['excluded_labels']}")
