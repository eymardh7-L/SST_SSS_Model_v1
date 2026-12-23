"""Relaxed versions of the model (Section 5.2, Table 3).

Two constraints of the model are tested by removing them, one at a time and together:

    free_flux          F_S is fitted together with the other parameters and may be negative
    surface_reference  the surface has its own lateral reference temperature T_lateral
    both               the two changes at once

A fourth version, temperature_only, keeps the model and drops the salinity term of the cost. It
shows how far the temperature error can fall when the fit ignores salinity.
"""
import numpy as np
from scipy.optimize import minimize

from .inversion import LOG_BOX, cost, misfit
from .model import REFERENCE
from .profiles import argo_profiles
from .records import load_record

FLUX_RANGE = (-2.0, 2.0)          # PSU/day
LOWEST_REFERENCE = 0.1            # degC
HIGHEST_REFERENCE = 40.0          # degC; the experiment variants_30C lowers it to 30

# name: (weight of the salinity error, is F_S free?, separate surface reference?)
VERSIONS = {
    "temperature_only": (0.0, False, False),
    "free_flux": (20.0, True, False),
    "surface_reference": (20.0, False, True),
    "both": (20.0, True, True),
}


def relaxed_coefficients(theta, F_S=None, T_lateral=None):
    """Fixed coefficients of a relaxed version.

    Replacing T_ref by T_lateral in the lateral exchange of the surface, k3 (T1 - T_ref), is the
    same as adding k3 (T_lateral - T_ref) to mu_0, so no new equation is needed.
    """
    c = REFERENCE
    if F_S is not None:
        c = c._replace(F_S=F_S)
    if T_lateral is not None:
        c = c._replace(mu_0=c.mu_0 + theta[2] * (T_lateral - theta[4]))
    return c


def _unpack(z, free_flux, separate_reference):
    """Split the vector of unknowns into (theta, F_S, T_lateral). The last two may be None."""
    extra = list(z[7:])
    F_S = extra.pop(0) if free_flux else None
    T_lateral = extra.pop(0) if separate_reference else None
    return np.exp(z[:7]), F_S, T_lateral


def fit_variants(index, versions=tuple(VERSIONS), highest_reference=HIGHEST_REFERENCE, starts=60):
    """Best SLSQP fit of each version, from random points and from the reference fit."""
    target = argo_profiles()[index].layer_means
    reference = np.array(load_record("reference_fits")[index]["parameters"])
    rng = np.random.default_rng(3000 + index)

    record = {}
    for name in versions:
        weight, free_flux, separate_reference = VERSIONS[name]
        box = list(LOG_BOX)
        known_start = list(np.log(reference))
        if free_flux:
            box.append(FLUX_RANGE)
            known_start.append(REFERENCE.F_S)
        if separate_reference:
            box.append((LOWEST_REFERENCE, highest_reference))
            known_start.append(reference[4])
        low, high = np.array(box).T

        def function(z):
            theta, F_S, T_lateral = _unpack(z, free_flux, separate_reference)
            return cost(theta, target, relaxed_coefficients(theta, F_S, T_lateral), weight)

        points = [rng.uniform(low, high) for _ in range(starts)] + [np.array(known_start)]
        runs = [minimize(function, point, method="SLSQP", bounds=box,
                         options=dict(maxiter=1000, ftol=1e-12)) for point in points]
        best = min(runs, key=lambda run: run.fun)

        theta, F_S, T_lateral = _unpack(best.x, free_flux, separate_reference)
        c = relaxed_coefficients(theta, F_S, T_lateral)
        record[name] = dict(parameters=theta.tolist(),
                            F_S=None if F_S is None else float(F_S),
                            T_lateral=None if T_lateral is None else float(T_lateral),
                            cost=float(best.fun), misfit=list(misfit(theta, target, c)))
    return record


def variants(index):
    """The four versions."""
    return fit_variants(index)


def variants_30C(index):
    """The versions with a separate surface reference, whose upper limit is lowered to 30 degC."""
    return fit_variants(index, versions=("surface_reference", "both"), highest_reference=30.0)
