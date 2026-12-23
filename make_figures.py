"""Draw the figures of the article in figures/, from the stored records.

    python make_figures.py            all of them
    python make_figures.py 2 7 S1     only these

Figure B1 integrates a stochastic system and takes about one minute.
"""
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.integrate import solve_ivp

from threelayer.comparison import SOLVER_NAMES, signed_rank_p_values
from threelayer.figure_style import (BLUE, CURVE, DASHED, DENSE, FINE_DASHED, FRAME, GREEN, INK,
                                     LAYER_COLORS, MAGENTA, ORANGE, PURPLE, RED, SECONDARY, TEAL,
                                     TEXT_WIDTH, nearest_point, panel_tag, save_figure, use_style)
from threelayer.model import (HOPF_HOPF, HOPF_HOPF_AMPLITUDES, HOPF_HOPF_THETA, REFERENCE,
                              REFERENCE_AMPLITUDES, REFERENCE_THETA, critical_amplitude,
                              rest_state, stability_margins, thermal_field, vector_field)
from threelayer.profiles import PROFILE_FILE, TAU_1, TAU_2, argo_profiles, layer_masks
from threelayer.records import load_record, reference_table
from threelayer.synthetic import (DEPTH, TARGETS, map_to_targets, noisy_profile,
                                  stochastic_ensemble)

DATA_FOLDER = PROFILE_FILE.parent
CELSIUS = r"$^{\circ}$C"

SOLVER_LINES = {
    "DE": (BLUE, "-"),
    "DA": (ORANGE, (0, (6, 2))),
    "L-BFGS-B": (GREEN, (0, (6, 1.5, 1, 1.5))),
    "SLSQP": (RED, "-"),
}


def figure_1():
    """Schematic of the three layers. The curves are drawn by hand and carry no data."""
    use_style(4.9, 0.62)
    figure, panels = plt.subplots(1, 2, constrained_layout=True)
    figure.get_layout_engine().set(w_pad=0.08)

    depth = np.linspace(0, 1, 800)
    interface_1, interface_2 = 0.15, 0.47

    def step(center, width):
        return 0.5 * (1 + np.tanh((center - depth) / width))

    temperature = 0.16 + 0.70 * step(0.255, 0.062) + 0.13 * np.exp(-depth / 0.5)
    salinity = 0.24 + 0.50 * (1 - step(0.245, 0.060)) + 0.10 * (1 - np.exp(-depth / 0.5))
    labels = {"Surface layer": interface_1 / 2,
              "Thermocline": (interface_1 + interface_2) / 2,
              "Deep ocean": (1 + interface_2) / 2}

    for axes, curve, color, name in ((panels[0], temperature, RED, f"Temperature ({CELSIUS})"),
                                     (panels[1], salinity, BLUE, "Salinity (PSU)")):
        axes.plot(curve, depth, color=color)
        axes.set(xlim=(0, 1.62), ylim=(1, 0), xticks=[], xlabel=name + r" $\rightarrow$")
        axes.xaxis.set_label_position("top")
        axes.set_yticks([interface_1, interface_2], [r"$\tau_1$", r"$\tau_2$"])
        axes.tick_params(length=0)
        for interface in (interface_1, interface_2):
            axes.axhline(interface, color="0.45", lw=0.3, ls=FINE_DASHED)
        for text, height in labels.items():
            axes.text(1.57, height, text, ha="right", va="center")
    panels[0].set_ylabel(r"$\leftarrow$ Depth (m)")
    save_figure(figure, "Figure_1")


def figure_2():
    """(a) Region of stability in the plane of the amplitudes. (b) One solution on each side."""
    stable, unstable = REFERENCE_AMPLITUDES, (8.0, 6.0)
    use_style(TEXT_WIDTH, 0.46)
    figure, (left, right) = plt.subplots(1, 2, constrained_layout=True, width_ratios=(1, 1.15))
    figure.get_layout_engine().set(w_pad=0.08)

    # Boundary: critical value of a2 for each a1 between zero and the critical amplitude a1c.
    a1_critical = stability_margins(REFERENCE_THETA)[2]
    a1 = np.linspace(0, a1_critical, 400)
    boundary = np.array([critical_amplitude(REFERENCE_THETA, REFERENCE, 1, value) for value in a1])
    left.fill_between(a1, 0, boundary, color="#e4f0e8", lw=0)
    left.plot(np.append(a1, a1_critical), np.append(boundary, 0), color=BLUE)
    left.plot(*stable, "o", ms=3, color=GREEN, zorder=5)
    left.plot(*unstable, "o", ms=3, color=RED, zorder=5)
    left.text(2.3, 0.46, "Stable", ha="center", va="center")
    left.text(2.3, 3.6, "Unstable", ha="center", va="center")
    left.text(5.75, 0.5, "(5, 0.5)", va="center")
    left.text(8, 5.35, "(8, 6)", ha="center", va="center")
    left.set(xlim=(0, 9), ylim=(0, 7), xlabel=f"$a_1$ ({CELSIUS})", ylabel=f"$a_2$ ({CELSIUS})")
    panel_tag(left, "(a)")

    # Both solutions start one degree away from the rest state in the two upper layers.
    start = np.append(rest_state(REFERENCE_THETA, REFERENCE), [0.0, 0.0])
    start[:2] += 1
    time = np.linspace(0, 100, 40001)
    for amplitudes, color, width, label in (
            (unstable, RED, 0.4, "$(a_1,a_2)=(8,6)$"),
            (stable, GREEN, 0.55, "$(a_1,a_2)=(5,0.5)$")):
        solution = solve_ivp(vector_field, (0, 100), start, t_eval=time, method="LSODA",
                             args=(REFERENCE_THETA, amplitudes), rtol=1e-9, atol=1e-11)
        right.plot(solution.t, solution.y[0], color=color, lw=width, label=label)
    right.set(xlim=(0, 40), ylim=(0, 42), xlabel="Time (days)", ylabel=f"$T_1$ ({CELSIUS})")
    right.legend(loc="upper right", fontsize=8.5, frameon=False)
    panel_tag(right, "(b)")
    save_figure(figure, "Figure_2")


def figure_3():
    """Hopf and Neimark-Sacker curves in the (k1, k2) plane, computed with MatCont."""
    hopf = np.loadtxt(DATA_FOLDER / "hopf_curve.csv", delimiter=",", skiprows=1)
    torus = np.loadtxt(DATA_FOLDER / "neimark_sacker_curve.csv", delimiter=",", skiprows=1)
    use_style(4.2, 0.74)
    figure, axes = plt.subplots(constrained_layout=True)
    axes.plot(*hopf.T, color=BLUE, label="Hopf")
    axes.plot(*torus.T, color=MAGENTA, label="Neimark-Sacker")
    axes.set(xlim=(0.44, 0.58), ylim=(0.5, 3),
             xlabel="$k_1$ (day$^{-1}$)", ylabel="$k_2$ (day$^{-1}$)")

    # name: position reported by MatCont, color, curve, and offset of the label in points
    points = {
        "HH": ((0.476507, 2.5845), RED, hopf, (8, 4)),
        "R3": ((0.467434, 2.49466), ORANGE, torus, (-6, 6)),
        "NSNS": ((0.464356, 1.57566), GREEN, torus, (-8, -4)),
        "LPNS": ((0.477662, 1.16906), PURPLE, torus, (-8, -4)),
    }
    for name, (position, color, curve, offset) in points.items():
        x, y = nearest_point(curve, *position, axes)
        axes.plot(x, y, "o", ms=3.8, mfc=color, mec="black", mew=FRAME, zorder=5)
        axes.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                      ha="left" if offset[0] > 0 else "right",
                      va="bottom" if offset[1] > 0 else "top")
    axes.tick_params(pad=4)
    axes.legend(loc="upper right", frameon=False)
    save_figure(figure, "Figure_3")


def figure_4():
    """Quasi-periodic orbit on the invariant torus, for mixing rates next to the point HH."""
    theta = HOPF_HOPF_THETA.copy()
    theta[:2] = 0.4657, 2.4778
    start = np.loadtxt(DATA_FOLDER / "torus_initial_condition.csv", delimiter=",", skiprows=1)
    solution = solve_ivp(thermal_field, (0, 150), start, t_eval=np.linspace(0, 150, 45001),
                         args=(theta, HOPF_HOPF_AMPLITUDES, HOPF_HOPF), method="DOP853",
                         rtol=1e-10, atol=1e-12)
    use_style(4.2, 0.74)
    figure = plt.figure()
    axes = figure.add_axes([0.13, -0.02, 0.86, 1.08], projection="3d")
    axes.plot(*solution.y[:3], color=BLUE, lw=0.18)
    axes.view_init(24, -122)
    axes.set_box_aspect((1.25, 1, 0.78), zoom=0.93)
    axes.set_xlabel(f"$T_1$ ({CELSIUS})", labelpad=7)
    axes.set_ylabel(f"$T_2$ ({CELSIUS})", labelpad=7)
    axes.zaxis.set_rotate_label(False)
    axes.set_zlabel(f"$T_3$ ({CELSIUS})", labelpad=13, rotation=90)
    axes.set_xticks([16.8, 16.9, 17.0, 17.1, 17.2])
    axes.set_yticks([13.32, 13.33, 13.34])
    axes.set_zticks([11.785, 11.790, 11.795, 11.800])
    axes.tick_params(pad=1)
    axes.zaxis.set_tick_params(pad=4)
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_visible(False)
        axis._axinfo["grid"].update(color="0.9", linewidth=0.25)   # no public option for this
        axis.line.set_linewidth(FRAME)
    save_figure(figure, "Figure_4")


def figure_5():
    """Observed profiles, their mean, and the 95% confidence interval of the mean."""
    profiles = argo_profiles().values()
    grid = np.arange(0, 2001, 5.0)

    def on_grid(field):
        """Interpolate one field of every profile, without extrapolating beyond its levels."""
        rows = []
        for profile in profiles:
            pressure, first = np.unique(profile.pressure, return_index=True)
            rows.append(np.interp(grid, pressure, getattr(profile, field)[first],
                                  left=np.nan, right=np.nan))
        return np.array(rows)

    use_style(TEXT_WIDTH, 0.60)
    figure, panels = plt.subplots(1, 2, sharey=True, constrained_layout=True)
    for axes, field, label, tag in ((panels[0], "temperature", f"Temperature ({CELSIUS})", "(a)"),
                                    (panels[1], "salinity", "Salinity (PSU)", "(b)")):
        values = on_grid(field)
        count = np.isfinite(values).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # no profile has a level at 0 m
            mean = np.nanmean(values, axis=0)
            half_width = 1.96 * np.nanstd(values, axis=0, ddof=1) / np.sqrt(count)

        axes.plot(values.T, grid, color="0.70", lw=0.13, zorder=1)
        shown = count >= len(values) / 2      # depths reached by at least half of the profiles
        axes.fill_betweenx(grid[shown], (mean - half_width)[shown], (mean + half_width)[shown],
                           color=TEAL, alpha=0.22, lw=0, zorder=2)
        axes.plot(mean[shown], grid[shown], color=TEAL, lw=0.65, zorder=3)
        for layer, color in zip(layer_masks(grid), LAYER_COLORS.values()):
            axes.plot([np.nanmean(mean[layer])] * 2, grid[layer][[0, -1]], color=color, lw=0.7,
                      solid_capstyle="butt", zorder=4)
        for interface in (TAU_1, TAU_2):
            axes.axhline(interface, color="0.45", lw=0.3, ls=FINE_DASHED, zorder=0)
        axes.set_xlabel(label)
        panel_tag(axes, tag)
    panels[0].set(ylim=(2000, 0), ylabel="Depth (m)")

    band = Rectangle((0, 0), 1, 1, fc=TEAL, alpha=0.22, lw=0)
    handles = [Line2D([], [], color="0.70", lw=0.4), (band, Line2D([], [], color=TEAL, lw=0.65))]
    handles += [Line2D([], [], color=color, lw=0.7) for color in LAYER_COLORS.values()]
    names = ["Profiles", "Mean, 95% CI"] + [f"{layer} mean" for layer in LAYER_COLORS]
    figure.legend(handles, names, loc="outside lower center", ncol=5, fontsize=8,
                  columnspacing=1.1, handlelength=1.5, frameon=False)
    save_figure(figure, "Figure_5")


def benchmark_values(quantity):
    """One quantity of the benchmark as a matrix, with a row per profile and a column per solver."""
    record = load_record("benchmark")
    return np.array([[record[i][name][quantity] for name in SOLVER_NAMES] for i in sorted(record)],
                    dtype=float)


def draw_distributions(axes, sample, label):
    """The values of each solver as points, with the quartiles and the median as a thin box."""
    rng = np.random.default_rng(3)      # horizontal scatter, only to separate the points
    for column in range(sample.shape[1]):
        scatter = rng.uniform(-0.19, 0.19, len(sample))
        axes.plot(column + 1 + scatter, sample[:, column], "o", ms=1.5, mfc="0.72", mec="none",
                  zorder=1)
    thin = dict(color=INK, lw=FRAME)
    axes.boxplot(sample, widths=0.52, showfliers=False, medianprops=dict(color=BLUE, lw=0.75),
                 boxprops=thin, whiskerprops=thin, capprops=thin, zorder=3)
    axes.set_yscale("log")
    axes.set(ylabel=label, xlim=(0.45, 4.55))
    axes.set_xticks(range(1, 5), SOLVER_NAMES, fontsize=8.5)
    axes.tick_params(axis="x", which="both", length=0)


def draw_p_values(axes, p_values):
    """Lower triangle of the pairwise p-values. Shaded cells are below the 5% level."""
    shade = "#dde6f3"
    for i in range(1, 4):
        for j in range(i):
            value = p_values[i, j]
            axes.add_patch(Rectangle((j, i - 1), 1, 1, fc=shade if value < 0.05 else "white",
                                     ec=INK, lw=0.3))
            axes.text(j + 0.5, i - 0.5, "$<$0.001" if value < 0.001 else f"{value:.3f}",
                      ha="center", va="center", fontsize=8.5)
    axes.set(xlim=(-0.02, 3.02), ylim=(3.02, -0.02))
    axes.set_xticks([0.5, 1.5, 2.5], SOLVER_NAMES[:3], fontsize=8.5)
    axes.set_yticks([0.5, 1.5, 2.5], SOLVER_NAMES[1:], fontsize=8.5)
    axes.minorticks_off()
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    axes.add_patch(Rectangle((1.62, 0.18), 0.2, 0.2, fc=shade, ec=INK, lw=0.3))
    axes.text(1.92, 0.28, "$p<0.05$", ha="left", va="center", fontsize=8.5)


def draw_comparison(quantity, label, name):
    """Distribution of a quantity over the profiles, beside the pairwise tests of that quantity."""
    sample = benchmark_values(quantity)
    use_style(TEXT_WIDTH, 0.47)
    figure, (left, right) = plt.subplots(1, 2, constrained_layout=True, width_ratios=(1.28, 1))
    figure.get_layout_engine().set(w_pad=0.07)
    draw_distributions(left, sample, label)
    draw_p_values(right, signed_rank_p_values(sample))
    panel_tag(left, "(a)")
    panel_tag(right, "(b)", x=-0.02)
    save_figure(figure, name)


def figure_6():
    """Cost of the four solvers."""
    draw_comparison("cost", "Composite cost", "Figure_6")


def figure_S1():
    """Run time of the four solvers."""
    draw_comparison("seconds", "Run time (s)", "Figure_S1")


def figure_7():
    """(a) Excess of the repeated fits over the reference cost. (b) Share of successful runs."""
    repeated, reference = load_record("benchmark_repeated"), load_record("reference_fits")
    use_style(TEXT_WIDTH, 0.47)
    figure, (left, right) = plt.subplots(1, 2, constrained_layout=True, width_ratios=(1.45, 1))
    figure.get_layout_engine().set(w_pad=0.07)

    for name, (color, line) in SOLVER_LINES.items():
        excess = np.sort(np.concatenate(
            [np.array(repeated[i][name]) / reference[i]["cost"] - 1 for i in repeated])) * 100
        share = 100 * np.arange(1, len(excess) + 1) / len(excess)
        # A few fits improve on the reference by a rounding error; the logarithmic axis needs
        # positive values.
        left.plot(np.clip(excess, 1e-4, None), share, color=color, ls=line, lw=CURVE, label=name)
    left.set(xscale="log", xlim=(1e-3, 1e3), ylim=(0, 100),
             xlabel="Excess over the reference cost (%)", ylabel="Share of the fits (%)")
    left.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    left.legend(loc="lower right", frameon=False, fontsize=8.5, handlelength=2.4)
    panel_tag(left, "(a)")

    # Filled markers: success means a finite cost. Open markers: SciPy reports convergence.
    finite = dict(marker="o", ls="none", ms=3.4, mfc=INK, mec=INK, mew=0.4)
    converged = {**finite, "mfc": "white"}
    for row, share in enumerate(100 * benchmark_values("success").mean(axis=0)):
        right.plot([80, share], [row, row], color="0.6", lw=0.3, zorder=1)
        right.plot(share, row, clip_on=False, zorder=4, **(finite if row < 2 else converged))
    right.set(xlim=(80, 101), ylim=(5.3, -0.6), xlabel="Successful runs (%)")
    right.set_yticks(range(4), SOLVER_NAMES, fontsize=8.5)
    right.set_xticks(range(80, 101, 5))
    right.tick_params(axis="y", which="both", length=0)
    right.legend(handles=[Line2D([], [], label="Finite cost", **finite),
                          Line2D([], [], label="Solver flag", **converged)],
                 loc="lower left", frameon=False, fontsize=8.5, handletextpad=0.1)
    panel_tag(right, "(b)")
    save_figure(figure, "Figure_7")


def figure_8():
    """(a) Temperature error by latitude. (b) Critical amplitudes of the well-fitted columns."""
    fits, ranges = reference_table(), load_record("near_optimal")
    use_style(TEXT_WIDTH, 0.5)
    figure, (left, right) = plt.subplots(1, 2, constrained_layout=True)
    figure.get_layout_engine().set(w_pad=0.08)

    points = left.scatter(fits.latitude, fits.rmse_T, c=fits.observed[:, 0], s=8, cmap="RdYlBu_r",
                          lw=0.3, edgecolor="0.15")
    left.axhline(1, color="0.35", lw=FRAME, ls=DASHED)
    left.set(xlabel="Latitude", ylabel=f"Temperature RMSE ({CELSIUS})",
             xlim=(-62, 23), ylim=(-0.25, 7.6))
    left.set_xticks([-60, -40, -20, 0, 20],
                    [r"60$^{\circ}$S", r"40$^{\circ}$S", r"20$^{\circ}$S", r"0$^{\circ}$",
                     r"20$^{\circ}$N"])
    bar = figure.colorbar(points, ax=left, pad=0.02, aspect=32)
    bar.set_label(f"Surface temperature ({CELSIUS})")
    bar.outline.set_linewidth(FRAME)
    bar.ax.tick_params(width=FRAME, length=2)
    panel_tag(left, "(a)")

    rows = np.flatnonzero(fits.well_fitted)
    rows = rows[np.argsort(fits.latitude[rows])]
    position = np.arange(len(rows))
    for column, color, marker, label, shift in (
            (2, ORANGE, "o", r"Surface, $a_1^{\mathrm{c}}$", -0.13),
            (3, GREEN, "s", r"Thermocline, $a_2^{\mathrm{c}}$", 0.13)):
        entries = [ranges[fits.index[row]] for row in rows]
        value, low, high = (np.array([entry[key][column] for entry in entries])
                            for key in ("point", "low", "high"))
        right.errorbar(position + shift, value, yerr=[value - low, high - value], fmt=marker,
                       ms=2.4, mfc="white", mew=0.5, color=color, lw=0.45, capsize=1.3,
                       capthick=0.4, label=label)
    right.set_xticks(position, [f"{-fits.latitude[row]:.1f}" for row in rows], rotation=90)
    right.minorticks_off()
    right.set(xlabel=r"Latitude ($^{\circ}$S)", ylabel=f"Critical amplitude ({CELSIUS})",
              ylim=(0, 29))
    right.legend(loc="upper right", fontsize=8.5, frameon=False)
    panel_tag(right, "(b)")
    save_figure(figure, "Figure_8")


def figure_B1():
    """Synthetic profiles for three intensities of the dynamical noise, ten realizations each."""
    intensities, realizations = (0.0, 0.02, 0.05), 10
    states = stochastic_ensemble(intensities, np.random.RandomState(2026), realizations)
    layer_values = map_to_targets(states[..., :6])
    rng = np.random.RandomState(7)
    profiles = [[noisy_profile(values, rng) for values in group] for group in layer_values]

    use_style(TEXT_WIDTH, 0.96)
    figure, panels = plt.subplots(2, 3, sharey=True, constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.85, realizations))
    for row, (label, targets, limits) in enumerate((
            (f"Temperature ({CELSIUS})", TARGETS[:3], (0, 30)),
            ("Salinity (PSU)", TARGETS[3:], (32.2, 35.8)))):
        for column, intensity in enumerate(intensities):
            axes = panels[row, column]
            for profile, color in zip(profiles[column], colors):
                axes.plot(profile[row], DEPTH, color=color, lw=DENSE)
            for target, color in zip(targets, LAYER_COLORS.values()):
                axes.axvline(target, color=color, lw=SECONDARY, ls=DASHED)
            axes.set(xlim=limits, xlabel=label)
            if row == 0:
                axes.set_title(rf"$\sigma_{{\mathrm{{base}}}}={intensity:.2f}$")
        panels[row, 0].set_ylabel("Depth (m)")
    panels[0, 0].set_ylim(2000, 0)
    handles = [Line2D([], [], color=color, lw=SECONDARY, ls=DASHED, label=f"{layer} target")
               for layer, color in LAYER_COLORS.items()]
    figure.legend(handles=handles, loc="outside lower center", ncol=3)
    save_figure(figure, "Figure_B1")


FIGURES = {"1": figure_1, "2": figure_2, "3": figure_3, "4": figure_4, "5": figure_5,
           "6": figure_6, "7": figure_7, "8": figure_8, "B1": figure_B1, "S1": figure_S1}

if __name__ == "__main__":
    for chosen in sys.argv[1:] or FIGURES:
        FIGURES[chosen]()
        plt.close("all")
