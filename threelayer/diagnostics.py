"""Diagnostics of the reference fits (Section 4.4).

Each function takes the index of a profile and returns the entry stored for it. The random numbers
of a profile come from its own seed, so the result does not depend on how the work is split.
"""
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import sobol_indices, uniform

from .inversion import (BOUNDS, LOG_BOX, LOG_LOWER, LOG_UPPER, best_refit, cost, misfit, refit)
from .model import REFERENCE, rest_state, stability_margins
from .profiles import argo_profiles, layer_masks
from .records import load_record
from .synthetic import layer_noise

NOISE_AMPLITUDES = (0.0, 0.1, 1.0)   # fractions of the noise of Appendix B in the twin experiment


def _target_and_fit(index):
    """Observed layer means of a profile and its reference parameter vector."""
    return (argo_profiles()[index].layer_means,
            np.array(load_record("reference_fits")[index]["parameters"]))


def _with_margins(theta):
    """The seven parameters followed by |e1|, |e2|, a1c, and a2c."""
    return np.concatenate([theta, stability_margins(theta)])


def sobol(index):
    """Sobol indices of the cost when the parameters vary by 50% around the reference fit."""
    target, theta = _target_and_fit(index)
    low = np.maximum(BOUNDS[:, 0], 0.5 * theta)
    high = np.minimum(BOUNDS[:, 1], 1.5 * theta)
    result = sobol_indices(
        func=lambda sample: np.array([cost(row, target, REFERENCE) for row in sample.T]),
        n=2048, dists=[uniform(a, b - a) for a, b in zip(low, high)],
        rng=np.random.default_rng(index))
    return dict(first_order=result.first_order.tolist(), total=result.total_order.tolist())


def bootstrap(index, replicates=200):
    """95% intervals of the parameters and of the margins, resampling the levels of each layer."""
    profile = argo_profiles()[index]
    _, theta = _target_and_fit(index)
    levels = [np.flatnonzero(layer) for layer in layer_masks(profile.pressure)]
    rng = np.random.default_rng(index)

    estimates = []
    for _ in range(replicates):
        drawn = [rng.choice(layer, len(layer)) for layer in levels]
        target = np.array([profile.temperature[rows].mean() for rows in drawn]
                          + [profile.salinity[rows].mean() for rows in drawn])
        estimate, _ = refit(target, np.log(theta))
        estimates.append(_with_margins(estimate))
    return dict(point=_with_margins(theta).tolist(),
                low=np.percentile(estimates, 2.5, axis=0).tolist(),
                high=np.percentile(estimates, 97.5, axis=0).tolist())


def cross_validation(index):
    """Leave one profile out: fix its mixing rates at the median of the others, refit the rest."""
    target, theta = _target_and_fit(index)
    others = [fit["parameters"][:3] for i, fit in load_record("reference_fits").items()
              if i != index]
    rates = np.median(others, axis=0)
    result = differential_evolution(
        lambda local: cost(np.concatenate([rates, local]), target, REFERENCE), BOUNDS[3:],
        maxiter=300, popsize=15, seed=1, tol=1e-8, polish=True)
    return dict(rates=rates.tolist(), free=list(misfit(theta, target)),
                common_rates=list(misfit(np.concatenate([rates, result.x]), target)))


def near_optimal(index, steps=60000):
    """Range of the critical amplitudes over the fits whose cost is within 5% of the minimum.

    A random walk explores that set of parameter vectors. Starting from the most extreme points of
    the walk, a constrained optimization then moves each critical amplitude to the edge of the set.
    """
    target, theta = _target_and_fit(index)
    limit = 1.05 * load_record("reference_fits")[index]["cost"]
    rng = np.random.default_rng(index)

    position = np.log(theta)
    visited = [position]
    for step in range(steps):
        # Move a random subset of the coordinates, by steps of three different sizes.
        proposal = position.copy()
        moved = rng.random(7) < 0.4
        proposal[moved] += (0.05 * rng.standard_normal(moved.sum())
                            * rng.choice([1, 0.1, 0.01], p=[0.4, 0.3, 0.3]))
        proposal = np.clip(proposal, LOG_LOWER, LOG_UPPER)
        if cost(np.exp(proposal), target, REFERENCE) <= limit:
            position = proposal
            if step % 20 == 0:
                visited.append(position)
    walk = np.array([stability_margins(np.exp(z)) for z in visited])

    extremes = [walk]
    for column in (2, 3):       # a1c and a2c
        for sign in (1, -1):    # smallest and largest value
            result = minimize(
                lambda z: sign * stability_margins(np.exp(z))[column],
                visited[int(np.argmin(sign * walk[:, column]))], method="SLSQP", bounds=LOG_BOX,
                constraints=[dict(type="ineq",
                                  fun=lambda z: limit - cost(np.exp(z), target, REFERENCE))],
                options=dict(maxiter=200))
            if cost(np.exp(result.x), target, REFERENCE) <= limit * (1 + 1e-6):
                extremes.append(stability_margins(np.exp(result.x))[None])
    values = np.concatenate(extremes)
    return dict(point=walk[0].tolist(), low=values.min(0).tolist(), high=values.max(0).tolist())


def _twin(theta, rng):
    """Recover a known parameter vector from its own layer means, at three noise amplitudes."""
    exact = rest_state(theta, REFERENCE)
    record = dict(true=_with_margins(theta).tolist())
    for amplitude in NOISE_AMPLITUDES:
        target = exact + amplitude * layer_noise(rng) if amplitude else exact
        estimate = best_refit(target, rng)
        record[str(amplitude)] = dict(estimate=_with_margins(estimate).tolist(),
                                      misfit=list(misfit(estimate, target)))
    return record


def twin_random(number):
    """Twin experiment with a random parameter vector, drawn from the ranges of Table S2."""
    rng = np.random.default_rng(5000 + number)
    u = rng.random(7)
    theta = np.array([
        0.1 * 30 ** u[0],       # k1 in [0.1, 3], on a logarithmic scale
        0.003 * 100 ** u[1],    # k2 in [0.003, 0.3], on a logarithmic scale
        0.1 * 200 ** u[2],      # k3 in [0.1, 20], on a logarithmic scale
        1 + 7 * u[3],           # T_deep in [1, 8]
        3 + 15 * u[4],          # T_ref in [3, 18]
        34.3 + 0.7 * u[5],      # S_deep in [34.3, 35]
        34 + 2 * u[6],          # S_ref in [34, 36]
    ])
    return _twin(theta, rng)


def twin_reference(index):
    """Twin experiment in which the true vector is the reference fit of a profile."""
    _, theta = _target_and_fit(index)
    return _twin(theta, np.random.default_rng(7000 + index))
