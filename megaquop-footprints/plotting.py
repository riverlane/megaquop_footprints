"""
Functions used for analysing decoding results and plotting Lambda.
"""
from collections import defaultdict
import csv
import numpy as np
from numpy.linalg import LinAlgError

import sinter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config


def run_mpl_config() -> None:
    """
    Set Matplotlib to use LaTeX rendering and configure font sizes.
    """

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "Computer Modern Roman"
    })

    plt.rc('font', size=config.MEDIUM_FONT_SIZE)
    plt.rc('axes', titlesize=config.LARGE_FONT_SIZE, linewidth=0.6)
    plt.rc('axes', labelsize=config.MEDIUM_FONT_SIZE)
    plt.rc('xtick', labelsize=config.SMALL_FONT_SIZE)
    plt.rc('ytick', labelsize=config.SMALL_FONT_SIZE)
    plt.rc(
        'legend',
        fontsize=config.SMALL_FONT_SIZE,
        handlelength=1.4,
        labelspacing=0.3,
        borderpad=0.4,
        columnspacing=0.8,
    )
    plt.rc('figure', titlesize=config.LARGE_FONT_SIZE)
    plt.rc('lines', linewidth=1, markersize=config.MARKER_SIZE)
    plt.rc('xtick.major', width=0.6, size=2.5)
    plt.rc('ytick.major', width=0.6, size=2.5)
    plt.rc('grid', linewidth=0.4)


def lep_range(shots: int, fails: int) -> tuple[float, float, float]:
    """
    Estimate the logical error probability and its confidence bounds.

    Returns:
        A tuple of (low, best, high) LEP estimates.
    """
    result = sinter.fit_binomial(
        num_shots=shots,
        num_hits=fails,
        max_likelihood_factor=config.MAX_BAYES_FACTOR,
    )
    return (result.low, result.best, result.high)


def lep_per_round_range(
    shots: int,
    fails: int,
    num_rounds: int,
) -> tuple[float, float, float]:
    """
    Convert a LEP range over `num_rounds` rounds into a per-round LEP range.

    Returns:
        A tuple of (low, best, high) per-round LEP estimates. Entries where
        the corresponding LEP exceeds 0.5 (i.e. the per-round rate cannot be
        recovered) are returned as NaN.
    """
    lep_low, lep_best, lep_high = lep_range(shots, fails)
    per_round_error_rates = []
    for lep in (lep_low, lep_best, lep_high):
        if lep > 0.5:
            per_round_error_rates.append(np.nan)
        else:
            per_round_error_rates.append(0.5 * (1 - (1 - 2 * lep) ** (1 / num_rounds)))
    return tuple(per_round_error_rates)


def lambda_and_offset(
    lep_per_round: np.ndarray,
    lep_per_round_error: np.ndarray,
    distances: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Fit an exponential error-suppression model
    ``lep_per_round = p_0 * Lambda ** (-(d+1)/2)`` to the per-round
    LEP data via a weighted linear fit in log-space.

    Returns:
        A tuple of (p_0, lambda_, p_0_error, lambda_error). All four values
        are NaN if the fit is singular, or if fewer than two usable points
        remain.
    """
    # A measured LEP of exactly zero (no logical errors seen in any shot) has
    # no logarithm and so carries no information for a log-space fit. Drop
    # such points explicitly rather than feeding log(0) to the fit.
    usable = lep_per_round > 0
    if np.count_nonzero(usable) < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    lep_per_round = lep_per_round[usable]
    lep_per_round_error = lep_per_round_error[usable]
    distances = distances[usable]

    ys = np.log(lep_per_round)
    xs = (distances + 1) / 2
    sigmas = lep_per_round_error / lep_per_round
    weights = 1 / sigmas
    try:
        fit_params, covariance_matrix = np.polyfit(
            x=xs,
            y=ys,
            deg=1,
            w=weights,
            cov="unscaled",
        )
        lambda_ = np.exp(-fit_params[0])
        p_0 = np.exp(fit_params[1])
        uncertainties = np.sqrt(np.diag(covariance_matrix))
        lambda_error = lambda_ * uncertainties[0]
        p_0_error = p_0 * uncertainties[1]
    except LinAlgError:
        return (np.nan, np.nan, np.nan, np.nan)
    return (p_0, lambda_, p_0_error, lambda_error)


def calculate_lep(p_0: float, lambda_: float, distance: float, num_rounds: int) -> float:
    """
    Compute the probability of any logical failure over `num_rounds` rounds,
    given the fitted model parameters `p_0` and `lambda_` (for the per-round
    probability of any X or Z logical failure) at a given `distance`.

    Returns:
        The logical error probability ``1 - (1 - eps_d) ** num_rounds``.
    """
    lep_per_round = p_0 * lambda_ ** (-(distance + 1) / 2)
    return 1 - (1 - lep_per_round) ** num_rounds


def quops_given_distance(p_0: float, lambda_: float, distance: float) -> float:
    """
    Compute the number of quantum operations (QuOps) achievable at a given
    code distance, assuming a `dxdxd` logical memory block. The QuOps count
    is the inverse of the probability of any (X or Z) logical failure over
    the block's d rounds.

    Returns:
        The number of QuOps achievable.
    """
    return 1 / calculate_lep(p_0, lambda_, distance, distance)


def distance_given_quops(p_0: float, lambda_: float, target_quops: float) -> float:
    """
    Find the minimum code distance required to reach `target_quops` for a
    `dxdxd` logical memory block, given the fitted `p_0` and `lambda_` of
    the combined (X or Z) logical error rate per round.

    Returns:
        The required distance, rounded to the nearest 0.1. 3 if the target
        is already met at the smallest distance searched, and NaN if the
        required distance exceeds the largest distance searched (999).
    """
    required_lep_of_dxdxd_block = 1 / target_quops
    vectorise_lep_of_dxdxd_block = np.vectorize(lambda x: calculate_lep(p_0, lambda_, x, x))

    # First evaluate at all interesting odd integer distances.
    distances_coarse = np.arange(3, 1000, 2)
    lep_of_dxdxd_blocks = vectorise_lep_of_dxdxd_block(distances_coarse)
    diffs_coarse = lep_of_dxdxd_blocks - required_lep_of_dxdxd_block

    # There are no roots to f(d) = required_lep - predicted_lep(d)
    if np.all(diffs_coarse < 0):
        print(
            f"Target of {target_quops:.0e} QuOps is already met at the smallest "
            f"distance searched - returning d={distances_coarse[0]}"
        )
        return float(distances_coarse[0])

    # Estimate the first root by finding first sign change.
    root_found = False
    for i in range(len(distances_coarse) - 1):
        if diffs_coarse[i] * diffs_coarse[i + 1] <= 0:
            root_found = True
            break

    if not root_found:
        print(
            f"Required distance to reach {target_quops:.0e} QuOps exceeds "
            f"{distances_coarse[-1]} - returning NaN"
        )
        return np.nan

    # Do a fine-grained second pass to find the intercept at the nearest decimal.
    distances_fine = np.arange(distances_coarse[i], distances_coarse[i + 1] + 0.1, 0.1)
    lep_of_dxdxd_blocks = vectorise_lep_of_dxdxd_block(distances_fine)
    min_index_fine = np.argmin(
        np.abs(lep_of_dxdxd_blocks - required_lep_of_dxdxd_block)
    )

    return round(distances_fine[min_index_fine], ndigits=1)


def format_fit_parameters(
    p_0: float,
    lambda_: float,
    p_0_error: float,
    lambda_error: float,
) -> str:
    """
    Format fitted Lambda-model parameters and their uncertainties as text.

    Returns:
        The formatted text.
    """
    return f"p_0={p_0:.4f}+-{p_0_error:.4f}, Lambda={lambda_:.2f}+-{lambda_error:.2f}"


def format_logical_metrics(
    p_0: float,
    lambda_: float,
    target_quops: float,
) -> tuple[str, float]:
    """
    Format the figures of merit derived from the fitted Lambda model
    (minimum distance, achievable QuOps and qubit count) as text, for a
    given QuOps target.

    Returns:
        A tuple of (formatted metrics text, minimum distance).
    """
    lines = []
    d_min = distance_given_quops(p_0, lambda_, target_quops)
    lines.append(f"Distance to reach target {target_quops:.0e} QuOps: {d_min:.2f}")
    if np.isnan(d_min):
        lines.append(f"Target {target_quops:.0e} QuOps not reachable - no viable distance")
        return "\n".join(lines), d_min
    min_viable_distance = int(np.ceil(d_min))
    if min_viable_distance % 2 == 0:
        min_viable_distance += 1
    quops_given_d = quops_given_distance(p_0, lambda_, min_viable_distance)
    lines.append(
        f"Quops at d={min_viable_distance}: {quops_given_d:.3e} = "
        f"{quops_given_d / target_quops:.2f} x {target_quops:.0e} QuOps"
    )
    lines.append(f"Qubit count at d={min_viable_distance}: {2 * min_viable_distance ** 2 - 1}")
    return "\n".join(lines), d_min


def filter_stats(
    stats: list[sinter.TaskStats],
    filter_params: dict[str, set]
) -> list[sinter.TaskStats]:
    """
    Keep only the stats whose json_metadata values match one of the allowed
    values for every parameter name in `filter_params`.

    Returns:
        Statistics after the filter has been applied.
    """
    filtered_stats = []
    for stat in stats:
        is_valid = True
        for param_name, alloweds in filter_params.items():
            if stat.json_metadata[param_name] not in alloweds:
                is_valid = False
                break
        if is_valid:
            filtered_stats.append(stat)
    return filtered_stats


def get_error_rates_and_distances(
    stats: list[sinter.TaskStats],
    num_rounds: int,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """
    Compute per-round LEP ranges (low, best, high) for each stat, split by
    logical basis.

    Returns:
        A tuple of (leps_x, leps_z, distances_x, distances_z), where
        leps_x(z) are arrays of shape (num_stats, 3).
    """
    lep_per_round_estimates_x = []
    lep_per_round_estimates_z = []
    distances_x = []
    distances_z = []
    for stat in stats:
        if stat.json_metadata['basis'] == 'X':
            lep_per_round_estimates_x.append(
                lep_per_round_range(
                    stat.shots - stat.discards,
                    stat.errors,
                    num_rounds,
                )
            )
            distances_x.append(stat.json_metadata['d'])
        else:
            lep_per_round_estimates_z.append(
                lep_per_round_range(
                    stat.shots - stat.discards,
                    stat.errors,
                    num_rounds,
                )
            )
            distances_z.append(stat.json_metadata['d'])
    leps_x = np.array(lep_per_round_estimates_x)
    leps_z = np.array(lep_per_round_estimates_z)
    return (leps_x, leps_z, distances_x, distances_z)


def _drop_nonfinite_points(
    leps_x: np.ndarray,
    leps_z: np.ndarray,
    distances: list[int],
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """
    Drop distances where either basis has a non-finite LEP bound (this
    happens when a confidence bound's per-round LEP is undefined, e.g. when
    the upper bound of the raw LEP is >= 0.5).

    Returns:
        A tuple of (leps_x, leps_z, distances) with the invalid rows removed,
        plus the list of distances that were dropped.
    """
    mask = np.all(np.isfinite(leps_x), axis=1) & np.all(np.isfinite(leps_z), axis=1)
    dropped = [d for d, keep in zip(distances, mask) if not keep]
    kept_distances = [d for d, keep in zip(distances, mask) if keep]
    return leps_x[mask], leps_z[mask], kept_distances, dropped


def plot_lambda_on_axis(
    ax: plt.Axes,
    stats: list[sinter.TaskStats],
    p_err: float,
    noise_model_name: str,
    show_ylabel: bool,
    distances: list[int] | None = None,
    show_upper_bounds: bool = False,
) -> tuple[str, list[str], dict[str, str]]:
    """
    Draw a Lambda plot (logical error rate per round vs. code distance) for
    a single noise model and physical error rate onto `ax`, comparing all
    decoders present in `stats`. The logical error rate is the per-round
    probability of any logical failure, combining the X- and Z-basis
    memory results with `combine_basis_leps`, and Lambda is fitted to it.

    Only results at `distances` are used (default:
    `CircuitParameters.DISTANCES`). If `show_upper_bounds` is set, distances
    with no observed logical errors are drawn as downward arrows at their
    LEP upper bound instead of being omitted.

    Returns:
        A tuple of (metrics text, names of the decoders that were plotted,
        Lambda label per decoder), where the text summarises the fitted model
        parameters and derived figures of merit for every decoder, and each
        label reads e.g. "mwpm, $\\Lambda=15.9\\pm0.7$".
    """

    if distances is None:
        distances = config.CircuitParameters.DISTANCES.value

    filter_params = {
        'p': {np.round(p_err, config.SIG_FIGS_IN_P_ERR)},
        'noise_model': {noise_model_name},
        'd': set(distances),
        'r': {config.CircuitParameters.ROUNDS_MEMORY.value},
    }

    # Split the result stats for each decoder
    stats_per_decoder = defaultdict(list)
    for stat in stats:
        stats_per_decoder[stat.decoder].append(stat)

    metrics_lines = []
    biggest_distance_needed = max(distances)
    plotted_decoders = []
    lambda_annotations = []

    # Extract Lambdas and QuOps metrics for each decoder
    for decoder_name, decoder_stats in stats_per_decoder.items():

        # Pick only the stats that exactly match the filter parameters
        filtered_stats = filter_stats(decoder_stats, filter_params)

        # Compute LEP per round and its bounds for each stat per logical basis
        leps_x, leps_z, distances_x, distances_z = get_error_rates_and_distances(
            filtered_stats, config.CircuitParameters.ROUNDS_MEMORY.value
        )
        if not distances_x or not distances_z:
            metrics_lines.append(
                f"\nSkipping {decoder_name} at {noise_model_name}, p={p_err:.5f}: no matching "
                "results for one or both bases (has the sweep been run for this "
                "noise model/p_err yet?)"
            )
            continue
        assert distances_x == distances_z, "X and Z bases must be sampled at the same distances"
        plotted_decoders.append(decoder_name)

        # Plot the per-round probability of any (X or Z) logical failure for
        # every distance with data, regardless of whether a fit can be
        # obtained below. The combination is increasing in both arguments,
        # so the confidence bounds are combined bound-wise.
        leps_xz = combine_basis_leps(leps_x, leps_z)
        lep_xz_err_minus = leps_xz[:, 1] - leps_xz[:, 0]
        lep_xz_err_plus = leps_xz[:, 2] - leps_xz[:, 1]
        # Distances where neither basis saw a logical error have no point
        # estimate to plot (LEP=0 has no place on a log axis).
        no_errors = leps_xz[:, 1] == 0
        ax.errorbar(
            np.array(distances_x)[~no_errors],
            leps_xz[:, 1][~no_errors],
            (lep_xz_err_minus[~no_errors], lep_xz_err_plus[~no_errors]),
            capthick=0.6,
            capsize=2,
            elinewidth=0.6,
            ecolor="black",
            marker=config.MARKER_INDEX[decoder_name],
            linestyle='None',
            color=config.COLOR_INDEX[decoder_name],
        )

        # Mark distances with no observed errors by their LEP upper bound
        if show_upper_bounds and np.any(no_errors):
            upper_bounds = leps_xz[:, 2][no_errors]
            ax.errorbar(
                np.array(distances_x)[no_errors],
                upper_bounds,
                yerr=0.5 * upper_bounds,
                uplims=True,
                capsize=2,
                elinewidth=0.6,
                marker='_',
                linestyle='None',
                color=config.COLOR_INDEX[decoder_name],
            )

        # Drop points with NaN values from the fit
        fit_leps_x, fit_leps_z, fit_distances, dropped_distances = _drop_nonfinite_points(
            leps_x, leps_z, distances_x
        )
        if dropped_distances:
            metrics_lines.append(
                f"\nNote: excluded distances {dropped_distances} for {decoder_name} from the "
                "fit (confidence bound touching/exceeding LEP=0.5); still shown in the plot."
            )
        if len(fit_distances) < 2:
            metrics_lines.append(
                f"\nSkipping fit for {decoder_name} at {noise_model_name}, p={p_err:.5f}: "
                "fewer than 2 distances with a well-defined LEP remain (more shots needed)."
            )
            lambda_annotations.append((decoder_name, "no fit"))
            continue

        # Fit Lambda to the combined (X or Z) per-round LEP. This fit
        # defines the QuOps metrics and the plotted curve.
        fit_leps_xz = combine_basis_leps(fit_leps_x, fit_leps_z)
        p_0, lambda_, p_0_error, lambda_error = lambda_and_offset(
            fit_leps_xz[:, 1],
            (fit_leps_xz[:, 2] - fit_leps_xz[:, 0]) / 2,
            np.array(fit_distances)
        )

        # Fit each basis separately too, reported for reference only
        p_0_x, lambda_x, p_0_error_x, lambda_error_x = lambda_and_offset(
            fit_leps_x[:, 1],
            (fit_leps_x[:, 2] - fit_leps_x[:, 0]) / 2,
            np.array(fit_distances)
        )
        p_0_z, lambda_z, p_0_error_z, lambda_error_z = lambda_and_offset(
            fit_leps_z[:, 1],
            (fit_leps_z[:, 2] - fit_leps_z[:, 0]) / 2,
            np.array(fit_distances)
        )

        # Record decoder metrics, and the distance/qubit count required to
        # reach each QuOps target in config.TARGET_QUOPS
        metrics_lines.append(f"\nDecoding with {decoder_name}\n")
        metrics_lines.append("Fit to combined X & Z (any logical failure):")
        metrics_lines.append(format_fit_parameters(p_0, lambda_, p_0_error, lambda_error))
        metrics_lines.append("Per-basis fits (for reference only, not used for QuOps):")
        metrics_lines.append(
            "X-memory: " + format_fit_parameters(p_0_x, lambda_x, p_0_error_x, lambda_error_x)
        )
        metrics_lines.append(
            "Z-memory: " + format_fit_parameters(p_0_z, lambda_z, p_0_error_z, lambda_error_z)
        )
        largest_d_min = 0
        for target_quops in config.TARGET_QUOPS:
            target_label = config.TARGET_QUOPS_LABELS[target_quops]
            metrics_lines.append(f"-- Target: {target_label} ({target_quops:.0e} QuOps) --")
            metrics_text, d_min = format_logical_metrics(p_0, lambda_, target_quops)
            metrics_lines.append(metrics_text)

            biggest_distance_needed = max(biggest_distance_needed, d_min)
            largest_d_min = max(largest_d_min, d_min)
            ax.scatter(
                [d_min],
                [1 / (target_quops * d_min)],
                marker=config.TARGET_QUOPS_MARKERS[target_quops],
                # scatter sizes markers by area, Line2D (legend) by width
                s=config.TARGET_QUOPS_MARKER_SIZE ** 2,
                color='black',
                zorder=3,
            )

        # Plot fitted Lambda curve, extending to the last data point or the
        # largest distance needed across all QuOps targets, if further.
        curve_end = max(largest_d_min, max(distances_x))
        last_sampled = max(np.array(distances_x)[~no_errors])
        solid_end = last_sampled if largest_d_min > last_sampled else curve_end
        segments = [
            (min(fit_distances), solid_end, config.LINESTYLE_INDEX[decoder_name]),
            (solid_end, curve_end, config.EXTRAPOLATION_LINESTYLE),
        ]
        for start, end, linestyle in segments:
            if end <= start:
                continue
            smooth_distance_range = np.linspace(start, end, 100)
            ax.plot(
                smooth_distance_range,
                [p_0 * lambda_ ** (-(d + 1) / 2) for d in smooth_distance_range],
                color=config.COLOR_INDEX[decoder_name],
                alpha=1,
                linestyle=linestyle,
            )

        lambda_annotations.append(
            (decoder_name, f"$\\Lambda{{=}}{lambda_:.1f}{{\\pm}}{lambda_error:.1f}$")
        )

    ax.set_title(f"{noise_model_name}, $p={format_p_latex(p_err)}$")
    ax.set_yscale('log')
    x_min = np.min(distances)
    x_max = np.max([np.max(distances), biggest_distance_needed])
    all_distances = np.arange(x_min, x_max+2, 2, dtype=int)
    ax.set_xticks(all_distances)
    ax.set_xticklabels(all_distances)
    ax.grid()
    if show_ylabel:
        ax.set_ylabel('Logical error per round, $\\varepsilon_d$')
    ax.set_xlabel('Code distance, $d$')

    lambda_labels = {
        decoder_name: f"{decoder_name}, {annotation}"
        for decoder_name, annotation in lambda_annotations
    }
    return "\n".join(metrics_lines), plotted_decoders, lambda_labels


def get_decoder_legend_handles(
    decoder_names: list[str],
    decoder_labels: dict[str, str],
) -> list[Line2D]:
    """
    Build legend proxy artists with one entry per decoder (matching its
    curve colour, marker and linestyle), in the order of `decoder_names`.
    Entries are labelled with `decoder_labels[decoder_name]` where given
    (e.g. including the fitted Lambda), else the decoder name.

    Returns:
        The list of proxy artists.
    """
    return [
        Line2D(
            [], [],
            color=config.COLOR_INDEX[decoder_name],
            marker=config.MARKER_INDEX[decoder_name],
            linestyle=config.LINESTYLE_INDEX[decoder_name],
            label=decoder_labels.get(decoder_name, decoder_name),
        )
        for decoder_name in decoder_names
    ]


def get_target_legend_handles() -> list[Line2D]:
    """
    Build legend proxy artists with one entry per QuOps target marker in
    `config.TARGET_QUOPS`.

    Returns:
        The list of proxy artists.
    """
    return [
        Line2D(
            [], [],
            color='black',
            marker=config.TARGET_QUOPS_MARKERS[target_quops],
            markersize=config.TARGET_QUOPS_MARKER_SIZE,
            linestyle='None',
            label=f"Target {config.TARGET_QUOPS_LABELS[target_quops]} reached",
        )
        for target_quops in config.TARGET_QUOPS
    ]


def combine_basis_leps(lep_x: float | np.ndarray, lep_z: float | np.ndarray) -> float | np.ndarray:
    """
    Combine the X- and Z-basis logical error probabilities into the
    probability that at least one of them fails, assuming independence.
    Applies elementwise to arrays.

    Returns:
        The combined logical error probability ``p_X + p_Z - p_X * p_Z``.
    """
    return lep_x + lep_z - lep_x * lep_z


def two_qubit_lep(lep: float) -> float:
    """
    Convert a single logical qubit LEP into the probability that either of
    two logical qubits fails, assuming they fail independently and with
    equal probability.

    Returns:
        The two-qubit LEP ``P_L = 2 * p_L - p_L ** 2``.
    """
    return 2 * lep - lep ** 2


def read_lattice_surgery_results() -> dict[str, dict[str, dict[int, tuple[int, int]]]]:
    """
    Read the lattice surgery and memory experiment results from
    `config.LATTICE_SURGERY_RESULT_NAME`.

    Returns:
        A nested dict indexed as ``results[experiment][basis][d]``, giving a
        tuple of (shots, errors).
    """
    results = defaultdict(lambda: defaultdict(dict))
    path = config.DECODING_RESULT_PATH / config.LATTICE_SURGERY_RESULT_NAME
    with open(path, newline='') as results_file:
        for row in csv.DictReader(results_file):
            results[row['experiment']][row['basis']][int(row['d'])] = (
                int(row['shots']),
                int(row['errors']),
            )
    return results


def make_lattice_surgery_plot() -> None:
    """
    Plot the logical error probability of the lattice surgery experiment
    against that of the memory experiment as a function of code distance,
    and save the figure as a PDF under `config.PLOT_PATH`.

    For each experiment, the X- and Z-basis LEPs are combined as
    ``p_L = p_L^X + p_L^Z - p_L^X p_L^Z``. The lattice surgery experiment
    acts on two logical qubits and is taken as the reference, so the
    single-qubit memory LEP is converted to a two-qubit LEP with
    `two_qubit_lep`. Both maps are increasing for LEPs below 1/2, so the
    confidence bounds are propagated by applying them to the corresponding
    per-basis bounds.
    """
    results = read_lattice_surgery_results()
    fig, ax = plt.subplots(figsize=config.LATTICE_SURGERY_FIGSIZE)
    all_distances = set()
    for experiment, label in config.EXPERIMENT_LABELS.items():
        results_x = results[experiment]['X']
        results_z = results[experiment]['Z']
        distances = sorted(results_x)
        all_distances.update(distances)
        leps = np.array([
            [
                combine_basis_leps(lep_x, lep_z)
                for lep_x, lep_z in zip(lep_range(*results_x[d]), lep_range(*results_z[d]))
            ]
            for d in distances
        ])
        if experiment == "memory":
            leps = two_qubit_lep(leps)
        ax.errorbar(
            distances,
            leps[:, 1],
            (leps[:, 1] - leps[:, 0], leps[:, 2] - leps[:, 1]),
            capthick=0.6,
            capsize=2,
            elinewidth=0.6,
            ecolor="black",
            marker=config.EXPERIMENT_MARKER_INDEX[experiment],
            linestyle='-',
            color=config.EXPERIMENT_COLOR_INDEX[experiment],
            label=label,
        )
    ax.set_yscale('log')
    ticks = sorted(all_distances)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks)
    ax.grid()
    ax.set_xlabel('Code distance, $d$')
    ax.set_ylabel('Two-qubit logical error probability, $P_L$')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.PLOT_PATH / "lattice_surgery_vs_memory.pdf")
    plt.close(fig)


def make_memory_plot() -> None:
    """
    For each physical error rate in `CircuitParameters.P_ERROR_RANGE`, build a
    single figure for quantum memory experiments with one subplot per noise model
    in `CircuitParameters.NOISE_MODEL_NAMES`, save the figure as a PDF and write
    the combined metrics to a text file under `config.PLOT_PATH`.
    """
    config.PLOT_PATH.mkdir(parents=True, exist_ok=True)
    stats = sinter.read_stats_from_csv_files(
        config.DECODING_RESULT_PATH / config.DECODING_RESULT_NAME
    )

    noise_models = config.CircuitParameters.NOISE_MODEL_NAMES.value
    for p_err in config.CircuitParameters.P_ERROR_RANGE.value:
        fig, axes = plt.subplots(
            1, len(noise_models), figsize=config.FIGSIZE, squeeze=False, sharey=True, sharex=True
        )
        metrics_sections = []
        for idx, ax, noise_model in zip(range(len(noise_models)), axes[0], noise_models):
            if idx > 0:
                show_ylabel = False
            else:
                show_ylabel = True
            metrics_text, panel_decoders, lambda_labels = plot_lambda_on_axis(
                ax, stats, p_err, noise_model, show_ylabel
            )
            metrics_sections.append(f"=== {noise_model} ===\n{metrics_text}")
            add_panel_label(ax, f"{chr(ord('a') + idx)})")
            # The top decade is headroom for the per-panel legend
            ax.set_ylim(1e-10, 1e-2)

            # Per-panel decoder legend carrying the fitted Lambdas, in the
            # top-right corner, which is always empty because the curves fall
            # from left to right. Listed in config.DECODERS order, and kept
            # compact so it fits within a narrow panel.
            if panel_decoders:
                ax.legend(
                    handles=get_decoder_legend_handles(
                        [decoder for decoder in config.DECODERS if decoder in panel_decoders],
                        lambda_labels,
                    ),
                    loc='upper right',
                    frameon=False,
                    handlelength=1.0,
                    handletextpad=0.4,
                    borderaxespad=0.2,
                )

        # One distance axis shared by all panels, spanning every panel's data
        # (sampled distances and QuOps target markers), padded to even limits
        x_extents = [ax.dataLim.intervalx for ax in axes[0] if np.isfinite(ax.dataLim.x0)]
        if x_extents:
            x_min = round(min(lo for lo, _ in x_extents))
            x_max = max(hi for _, hi in x_extents)
            x_upper = 2 * int(np.ceil((x_max + 0.5) / 2))
            ticks = list(range(x_min, x_upper + 1, 2))
            for ax in axes[0]:
                ax.set_xticks(ticks)
                ax.set_xticklabels(ticks)
            axes[0][0].set_xlim(x_min - 1, x_upper)

        # One shared legend underneath all panels for the QuOps target markers
        handles = get_target_legend_handles()
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=len(handles),
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        base_name = f"lambda_plot_p{p_err:.5f}"
        fig_path = config.PLOT_PATH / f"{base_name}.pdf"
        metrics_path = config.PLOT_PATH / f"{base_name}_metrics.txt"
        fig.savefig(fig_path)
        metrics_path.write_text("\n\n".join(metrics_sections))
        plt.close(fig)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    """
    Write a panel label such as "a)" above the top-left corner of `ax`, on
    the same baseline as the axis title.
    """
    ax.set_title(label, loc='left', fontsize=config.PANEL_LABEL_FONT_SIZE)


def format_p_latex(p_err: float) -> str:
    """
    Format a physical error rate in LaTeX scientific notation.

    Returns:
        The formatted string, e.g. ``5\\times10^{-4}`` for 5e-4.
    """
    mantissa, exponent = f"{p_err:.0e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def make_standalone_lambda_plot(
    noise_model: str,
    p_err: float,
    distances: list[int],
) -> None:
    """
    Build a single-panel Lambda plot for one noise model at one physical
    error rate, restricted to `distances`, save it as a PDF and write its
    metrics to a text file under `config.PLOT_PATH`. Distances with no
    observed logical errors are shown as upper bounds.
    """
    config.PLOT_PATH.mkdir(parents=True, exist_ok=True)
    stats = sinter.read_stats_from_csv_files(
        config.DECODING_RESULT_PATH / config.DECODING_RESULT_NAME
    )

    fig, ax = plt.subplots(figsize=config.STANDALONE_FIGSIZE)
    metrics_text, decoders_plotted, lambda_labels = plot_lambda_on_axis(
        ax,
        stats,
        p_err,
        noise_model,
        show_ylabel=True,
        distances=distances,
        show_upper_bounds=True,
    )
    add_panel_label(ax, config.STANDALONE_PANEL_LABEL)
    ax.legend(
        handles=get_decoder_legend_handles(
            [decoder for decoder in config.DECODERS if decoder in decoders_plotted],
            lambda_labels,
        ),
        loc='upper right',
        frameon=False,
    )
    fig.legend(
        handles=get_target_legend_handles(),
        loc='lower center',
        ncol=1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))

    base_name = f"lambda_plot_{noise_model}_p{p_err:.5f}"
    fig.savefig(config.PLOT_PATH / f"{base_name}.pdf")
    (config.PLOT_PATH / f"{base_name}_metrics.txt").write_text(
        f"=== {noise_model} ===\n{metrics_text}"
    )
    plt.close(fig)


def make_plots()-> None:
    """
    Generate PDF figures for memory and lattice surgery decoding simulations,
    plus a standalone Lambda plot for `config.STANDALONE_NOISE_MODEL` at
    `config.STANDALONE_P_ERR`.
    """
    run_mpl_config()
    make_memory_plot()
    make_standalone_lambda_plot(
        config.STANDALONE_NOISE_MODEL,
        config.STANDALONE_P_ERR,
        config.STANDALONE_DISTANCES,
    )
    make_lattice_surgery_plot()
