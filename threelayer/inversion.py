"""Inverse problem: cost function, solvers, and reference fit (Sections 4.2 and 4.3)."""
import time

import numpy as np
from numba import njit
from scipy.optimize import differential_evolution, dual_annealing, minimize

from .model import REFERENCE, REFERENCE_THETA, rest_state

# Box constraints of the seven parameters (Table S2), in the order of model.PARAMETER_NAMES.
BOUNDS = np.array([
    (1e-4, 5.0), (1e-4, 5.0), (1e-3, 100.0),  # k1, k2, k3
    (0.1, 10.0), (0.1, 30.0),                 # T_deep, T_ref
    (33.0, 37.0), (33.0, 37.0),               # S_deep, S_ref
])

# The parameters span several orders of magnitude, so every search runs in z = log(theta).
LOG_LOWER, LOG_UPPER = np.log(BOUNDS).T
LOG_BOX = list(zip(LOG_LOWER, LOG_UPPER))

PENALTY = 1e10            # cost of a parameter vector with an unphysical rest state


# Cost

@njit(cache=True)
def cost(theta, target, c, salinity_weight=20.0, regularization=1e-4):
    """Composite cost: temperature RMSE + weighted salinity RMSE + penalty on the mixing rates."""
    for value in theta:
        if value <= 0:
            return PENALTY
    s = rest_state(theta, c)
    if min(s[3], s[4], s[5]) < 0 or min(s[0], s[1], s[2]) <= -10 or max(s[0], s[1], s[2]) >= 50:
        return PENALTY
    rmse_T = np.sqrt(((s[0] - target[0])**2 + (s[1] - target[1])**2 + (s[2] - target[2])**2) / 3)
    rmse_S = np.sqrt(((s[3] - target[3])**2 + (s[4] - target[4])**2 + (s[5] - target[5])**2) / 3)
    penalty = np.log10(theta[0])**2 + np.log10(theta[1])**2 + np.log10(theta[2])**2
    return rmse_T + salinity_weight * rmse_S + regularization * penalty


def misfit(theta, target, c=REFERENCE):
    """Return (RMSE_T, RMSE_S) of the rest state against the observed layer means."""
    error = rest_state(np.asarray(theta, float), c) - target
    return float(np.sqrt(np.mean(error[:3]**2))), float(np.sqrt(np.mean(error[3:]**2)))


# The four solvers of the benchmark (settings of Table S1)

DIFFERENTIAL_EVOLUTION = dict(strategy="best1bin", popsize=12, maxiter=150, mutation=(0.5, 1.5),
                              recombination=0.7, tol=1e-7, polish=True)
DUAL_ANNEALING = dict(maxiter=200, initial_temp=5230.0, restart_temp_ratio=2e-5)
LOCAL_OPTIONS = dict(maxiter=500, ftol=1e-9)


def _back_to_theta(result):
    """Undo the logarithm in the solution returned by SciPy."""
    result.x = np.exp(result.x)
    return result


def _differential_evolution(function, seed):
    return _back_to_theta(differential_evolution(
        lambda z: function(np.exp(z)), LOG_BOX, seed=seed, **DIFFERENTIAL_EVOLUTION))


def _dual_annealing(function, seed):
    return _back_to_theta(dual_annealing(
        lambda z: function(np.exp(z)), LOG_BOX, seed=seed, **DUAL_ANNEALING))


def _local_solver(method):
    """A gradient solver started from one random point of the box."""
    def run(function, seed):
        start = np.random.RandomState(seed).uniform(LOG_LOWER, LOG_UPPER)
        return _back_to_theta(minimize(
            lambda z: function(np.exp(z)), start, method=method, bounds=LOG_BOX,
            options=LOCAL_OPTIONS))
    return run


SOLVERS = {
    "DE": _differential_evolution,
    "DA": _dual_annealing,
    "L-BFGS-B": _local_solver("L-BFGS-B"),
    "SLSQP": _local_solver("SLSQP"),
}
GLOBAL_SOLVERS = ("DE", "DA")

# The same benchmark with the two global solvers searching in theta instead of log(theta). It
# measures how much of their performance is due to the change of coordinates (Section S2).
SOLVERS_ORIGINAL_COORDINATES = {
    **SOLVERS,
    "DE": lambda f, seed: differential_evolution(f, BOUNDS, seed=seed, **DIFFERENTIAL_EVOLUTION),
    "DA": lambda f, seed: dual_annealing(f, BOUNDS, seed=seed, **DUAL_ANNEALING),
}


def run_solvers(target, seed, solvers=SOLVERS):
    """Fit one profile with every solver and record cost, evaluations, run time, and success."""
    def function(theta):
        return cost(np.asarray(theta, float), target, REFERENCE)

    function(REFERENCE_THETA)  # Numba compiles on the first call, which must not count as run time
    record = {}
    for name, solver in solvers.items():
        begin = time.perf_counter()
        result = solver(function, seed)
        seconds = time.perf_counter() - begin
        # The global solvers have no convergence test comparable to that of a gradient method, so
        # they succeed when they return a cost below the penalty level.
        if name in GLOBAL_SOLVERS:
            success = bool(np.isfinite(result.fun) and result.fun < 1e6)
        else:
            success = bool(result.success)
        record[name] = dict(parameters=[float(x) for x in result.x], cost=float(result.fun),
                            evaluations=int(result.nfev), seconds=seconds, success=success)
    return record


# Reference fit and repeated fits

def reference_fit(target, seed, starts=120):
    """Lowest cost found by many SLSQP runs, polished with Nelder-Mead.

    The cost has a kink where the salinity error vanishes, and about half of the fits end there.
    Gradient methods stop early at a kink, which is the reason for the polishing.
    """
    rng = np.random.default_rng(seed)

    def function(z):
        return cost(np.exp(z), target, REFERENCE)

    runs = []
    for _ in range(starts):
        result = minimize(function, rng.uniform(LOG_LOWER, LOG_UPPER), method="SLSQP",
                          bounds=LOG_BOX, options=dict(maxiter=1000, ftol=1e-12))
        runs.append((result.fun, tuple(result.x)))
    best_cost, best = min(runs)
    best = np.array(best)

    for attempt in range(6):
        # The first simplex starts at the best SLSQP point and the others close to it.
        shift = rng.normal(0, 0.02, 7) * (attempt > 0)
        result = minimize(function, np.clip(best + shift, LOG_LOWER, LOG_UPPER),
                          method="Nelder-Mead", bounds=LOG_BOX,
                          options=dict(maxiter=8000, maxfev=8000, xatol=1e-10, fatol=1e-12,
                                       adaptive=True))
        if result.fun < best_cost:
            best_cost, best = result.fun, result.x

    close = sum(value < 1.01 * best_cost for value, _ in runs)
    return dict(cost=float(best_cost), parameters=np.exp(best).tolist(),
                starts=starts, starts_within_1_percent=int(close))


def refit(target, log_start):
    """One SLSQP fit from a given starting point. Returns (theta, cost)."""
    result = minimize(lambda z: cost(np.exp(z), target, REFERENCE), log_start, method="SLSQP",
                      bounds=LOG_BOX, options=dict(maxiter=600, ftol=1e-10))
    return np.exp(result.x), float(result.fun)


def best_refit(target, rng, starts=8):
    """Best of several SLSQP fits from random points of the box."""
    fits = [refit(target, LOG_LOWER + rng.random(7) * (LOG_UPPER - LOG_LOWER))
            for _ in range(starts)]
    return min(fits, key=lambda fit: fit[1])[0]
