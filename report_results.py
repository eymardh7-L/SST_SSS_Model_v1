"""Print the numbers of Section 5 and of Section S3, computed from the stored records.

    python report_results.py

The parts follow the order of the article. Tables 3, 4, and 5 are printed with their own layout.
"""
import numpy as np

from threelayer.comparison import (PAIRS, SOLVER_NAMES, TIE_DECIMALS, friedman,
                                   mean_rank_p_values, mean_ranks, signed_rank_p_values)
from threelayer.inversion import BOUNDS, LOG_LOWER, LOG_UPPER, misfit
from threelayer.model import PARAMETER_NAMES, stability_margins
from threelayer.profiles import argo_profiles, read_profiles
from threelayer.records import load_record, reference_table
from threelayer.variants import VERSIONS, relaxed_coefficients

QUANTITIES = PARAMETER_NAMES + ("|e1|", "|e2|", "a1c", "a2c")
NOISE = ("0.0", "0.1", "1.0")

FITS = reference_table()
BANDS = {
    "60-40S": FITS.latitude < -40,
    "40-20S": (FITS.latitude >= -40) & (FITS.latitude < -20),
    "20S-20N": FITS.latitude >= -20,
    "All": np.full(len(FITS.index), True),
}


def heading(text):
    print(f"\n{text}\n" + "-" * len(text))


def column(record, *keys):
    """Collect one entry of a record for every profile, in the order of the reference table."""
    rows = []
    for index in FITS.index:
        entry = record[index]
        for key in keys:
            entry = entry[key]
        rows.append(entry)
    return np.array(rows, dtype=float)


def numbers(values, digits=3):
    return "  ".join(f"{value:.{digits}f}" for value in np.atleast_1d(values))


def at_bound(theta, side=None):
    """Which parameters sit at a bound of the box, within 0.1% of its width on a log scale."""
    tolerance = 1e-3 * (LOG_UPPER - LOG_LOWER)
    lower = np.log(theta) - LOG_LOWER < tolerance
    upper = LOG_UPPER - np.log(theta) < tolerance
    return {"lower": lower, "upper": upper}.get(side, lower | upper)


def report_profiles():
    heading("Section 4.1: Argo profiles")
    retained, without_flags = argo_profiles(), read_profiles(use_flags=False)
    longitude = [profile.longitude for profile in retained.values()]
    print(f"retained {len(retained)}, or {len(without_flags)} when the quality flags are ignored")
    print(f"latitude {FITS.latitude.min():.1f} to {FITS.latitude.max():.1f}, "
          f"longitude {min(longitude):.1f} to {max(longitude):.1f}")
    print(f"profiles with a surface fresher than the thermocline: {FITS.fresher_surface.sum()}")


def compare_solvers(name, sample):
    """Friedman test and the two pairwise tests for one quantity."""
    statistic, p_value = friedman(sample)
    print(f"\n{name}: medians {numbers(np.median(sample, axis=0), 4)} | mean ranks "
          f"{numbers(mean_ranks(sample), 2)} | Friedman {statistic:.1f}, p = {p_value:.1e}")
    signed, ranked = signed_rank_p_values(sample), mean_rank_p_values(sample)
    rounded = np.round(sample, TIE_DECIMALS)
    for i, j in PAIRS:
        lower = (rounded[:, i] < rounded[:, j]).sum()
        higher = (rounded[:, i] > rounded[:, j]).sum()
        print(f"   {SOLVER_NAMES[i]:9s} against {SOLVER_NAMES[j]:9s} lower on {lower:2d}, "
              f"higher on {higher:2d} | signed-rank p = {signed[i, j]:.2g} | "
              f"mean-rank p = {ranked[i, j]:.2g}")


def report_benchmark():
    heading("Section 5.1 and Section S3: comparison of the solvers")
    record, original = load_record("benchmark"), load_record("benchmark_original_coordinates")
    print("order of the columns:", ", ".join(SOLVER_NAMES))

    def matrix(quantity, source=record):
        return np.array([column(source, name, quantity) for name in SOLVER_NAMES]).T

    costs = matrix("cost")
    errors = np.array([[misfit(record[index][name]["parameters"], target) for name in SOLVER_NAMES]
                       for index, target in zip(FITS.index, FITS.observed)])
    compare_solvers("Cost", costs)
    compare_solvers("Temperature error", errors[..., 0])
    compare_solvers("Salinity error", errors[..., 1])
    compare_solvers("Run time", matrix("seconds"))

    excess = costs / FITS.cost[:, None] - 1
    print("\nmedian evaluations   ", numbers(np.median(matrix("evaluations"), axis=0), 0))
    print("successful runs      ", numbers(matrix("success").sum(axis=0), 0))
    print("within 1% of the reference  ", numbers((excess <= 0.01).sum(axis=0), 0))
    print("within 10%                  ", numbers((excess <= 0.10).sum(axis=0), 0))
    print("more than 50% above lowest  ",
          numbers((costs > 1.5 * costs.min(axis=1, keepdims=True)).sum(axis=0), 0))
    print("median cost when DE and DA search in the original coordinates:",
          numbers(np.median(matrix("cost", original), axis=0)))


def report_repeated_benchmark():
    heading("Section 5.1 and Section S3: twenty other sets of seeds")
    record = load_record("benchmark_repeated")
    # Axes: solver, profile, repetition.
    costs = np.array([column(record, name) for name in SOLVER_NAMES])
    excess = costs / FITS.cost[:, None] - 1
    for name, values in zip(SOLVER_NAMES, excess):
        print(f"{name:9s} fits {values.size}, within 1% / 10% of the reference: "
              f"{100 * (values <= 0.01).mean():.1f}% / {100 * (values <= 0.10).mean():.1f}%")
    print(f"largest improvement on the reference cost: {-excess.min():.1e}")

    samples = [costs[..., k].T for k in range(costs.shape[2])]
    signed = np.array([signed_rank_p_values(sample) for sample in samples])
    ranked = np.array([mean_rank_p_values(sample) for sample in samples])
    ranks = np.array([mean_ranks(sample) for sample in samples])
    for i, j in PAIRS:
        print(f"{SOLVER_NAMES[i]:9s} against {SOLVER_NAMES[j]:9s} significant in "
              f"{(signed[:, i, j] < 0.05).sum():2d} sets (signed-rank), "
              f"{(ranked[:, i, j] < 0.05).sum():2d} (mean ranks) | {SOLVER_NAMES[i]} has the lower "
              f"mean rank in {(ranks[:, i] < ranks[:, j]).sum():2d}")


def report_reference_fits():
    heading("Section 5.2: reference fits")
    print(f"median cost {np.median(FITS.cost):.3f} | salinity error below 0.001 in "
          f"{(FITS.rmse_S < 1e-3).sum()} profiles | temperature error at most one degree in "
          f"{FITS.well_fitted.sum()}")
    print("correlation of the temperature error with the surface temperature: "
          f"{np.corrcoef(FITS.rmse_T, FITS.observed[:, 0])[0, 1]:.2f}")
    print("median rates k1, k2, k3:", numbers(np.median(FITS.theta[:, :3], axis=0), 4))
    lower, upper = at_bound(FITS.theta, "lower"), at_bound(FITS.theta, "upper")
    for k, name in enumerate(PARAMETER_NAMES):
        print(f"   {name:7s} at the lower bound {BOUNDS[k, 0]:g} in {lower[:, k].sum():2d}, "
              f"at the upper bound {BOUNDS[k, 1]:g} in {upper[:, k].sum():2d}")


def report_variants():
    heading("Table 3: relaxed versions of the model (median temperature error, degC)")
    print(f"{'version':26s}" + "".join(f"{band:>9s}" for band in BANDS) + "  columns <= 1 degC"
          "  median salinity error")

    def row(name, rmse_T, rmse_S):
        medians = "".join(f"{np.median(rmse_T[band]):9.2f}" for band in BANDS.values())
        print(f"{name:26s}{medians}{(rmse_T <= 1).sum():12d}{np.median(rmse_S):21.3f}")

    row("model as formulated", FITS.rmse_T, FITS.rmse_S)
    for experiment, label in (("variants", ""), ("variants_30C", " (limit 30 degC)")):
        record = load_record(experiment)
        for version in record[FITS.index[0]]:
            row(version + label, *column(record, version, "misfit").T)
    flux = column(load_record("variants"), "free_flux", "F_S")
    print(f"free F_S is negative in {(flux < 0).sum()} columns, "
          f"{(FITS.fresher_surface & (flux < 0)).sum()} of them with a fresher surface")


def report_margins():
    heading("Section 5.3: critical amplitudes of the well-fitted columns")
    good = np.flatnonzero(FITS.well_fitted)
    good = good[np.argsort(FITS.latitude[good])]
    ranges = load_record("near_optimal")
    widths = []
    print("latitude  RMSE_T  a1c [range of nearly optimal fits]   a2c [range]")
    for row in good:
        entry = ranges[FITS.index[row]]
        point, low, high = (np.array(entry[key][2:]) for key in ("point", "low", "high"))
        widths.append((high - low) / point)
        print(f"{FITS.latitude[row]:8.1f}  {FITS.rmse_T[row]:6.2f}  {point[0]:5.2f} "
              f"[{low[0]:5.2f}, {high[0]:5.2f}]                 {point[1]:5.2f} "
              f"[{low[1]:5.2f}, {high[1]:5.2f}]")
    margins = FITS.margins[good, 2:]
    fresher = good[FITS.fresher_surface[good]]
    print("median relative width of the ranges:", numbers(np.median(widths, axis=0)))
    print(f"a2c is the smaller one in {(margins[:, 1] < margins[:, 0]).sum()} of {len(good)}")
    print(f"fresher surface in {len(fresher)}, with a salinity error up to "
          f"{FITS.rmse_S[fresher].max():.2f}")
    bound = at_bound(FITS.theta[good])
    print(f"some parameter at a bound in {bound.any(axis=1).sum()}; T_ref in {bound[:, 4].sum()}")

    print("\nrelative change of (a1c, a2c) in the relaxed versions")
    record, south = load_record("variants"), FITS.latitude[good] < -50
    for version in list(VERSIONS)[1:]:
        relaxed = []
        for row in good:
            entry = record[FITS.index[row]][version]
            theta = np.array(entry["parameters"])
            c = relaxed_coefficients(theta, entry["F_S"], entry["T_lateral"])
            relaxed.append(stability_margins(theta, c)[2:])
        relaxed = np.array(relaxed)
        change = np.abs(relaxed / margins - 1)
        same = np.array_equal(relaxed[:, 1] < relaxed[:, 0], margins[:, 1] < margins[:, 0])
        print(f"   {version:18s} median {numbers(np.median(change, axis=0))} | largest "
              f"{numbers(change.max(axis=0), 2)} | largest change of a1c south of 50S "
              f"{change[south, 0].max():.3f} | same smaller amplitude: {same}")


def twin_arrays(name):
    """True values and estimates (one array per noise amplitude) of a twin experiment."""
    record = load_record(name)
    true = np.array([record[i]["true"] for i in sorted(record)])
    return true, {level: np.array([record[i][level]["estimate"] for i in sorted(record)])
                  for level in NOISE}


def error_against_constant(true, estimate):
    """Median error divided by that of the best constant guess, with logarithms for the rates."""
    true, estimate = true.copy(), estimate.copy()
    true[:, :3], estimate[:, :3] = np.log(true[:, :3]), np.log(estimate[:, :3])
    spread = np.median(np.abs(true - np.median(true, axis=0)), axis=0)
    return np.median(np.abs(estimate - true), axis=0) / spread


def report_information():
    heading("Table 4: information in the layer means")
    total = column(load_record("sobol"), "total")
    record = load_record("bootstrap")
    point, low, high = (column(record, key) for key in ("point", "low", "high"))
    width = np.median((high - low) / np.abs(point), axis=0)
    bound = at_bound(FITS.theta).sum(axis=0)
    true, estimates = twin_arrays("twin_random")
    errors = [error_against_constant(true, estimates[level]) for level in NOISE]

    print("quantity   Sobol S_T  bootstrap width  at a bound   twin error: no noise, 0.1, 1.0")
    for k, name in enumerate(QUANTITIES):
        if name in ("|e1|", "|e2|"):
            continue
        sobol = f"{total[:, k].mean():9.3f}{'':4s}" if k < 7 else f"{'--':>9s}{'':4s}"
        count = f"{bound[k]:10d}" if k < 7 else f"{'--':>10s}"
        print(f"{name:9s}{sobol}{width[k]:14.3f}{count}{'':12s}"
              + "".join(f"{error[k]:8.2f}" for error in errors))
    print(f"S_ref has the largest index in {(total.argmax(axis=1) == 6).sum()} profiles")

    print("\nmedian relative error of (a1c, a2c) in the twin experiments")
    for level in NOISE:
        relative = np.abs(estimates[level] / true - 1)[:, 9:]
        print(f"   random vectors, noise {level}: {numbers(np.median(relative, axis=0))}")
    true, estimates = twin_arrays("twin_reference")
    for level in NOISE:
        relative = np.abs(estimates[level] / true - 1)[FITS.well_fitted, 9:]
        print(f"   well-fitted columns, noise {level}: {numbers(np.median(relative, axis=0))}"
              f", largest {numbers(relative.max(axis=0), 2)}")


def report_cross_validation():
    heading("Table 5: free fit and fit with common mixing rates (median errors)")
    record = load_record("cross_validation")
    free, common = column(record, "free"), column(record, "common_rates")
    print("latitude  profiles   RMSE_T free, common    RMSE_S free, common")
    for band, rows in BANDS.items():
        a, b = np.median(free[rows], axis=0), np.median(common[rows], axis=0)
        print(f"{band:9s}{rows.sum():6d}{a[0]:12.2f}{b[0]:8.2f}{a[1]:16.3f}{b[1]:8.3f}")


if __name__ == "__main__":
    report_profiles()
    report_benchmark()
    report_repeated_benchmark()
    report_reference_fits()
    report_variants()
    report_margins()
    report_information()
    report_cross_validation()
