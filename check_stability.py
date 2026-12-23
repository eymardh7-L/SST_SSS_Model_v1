"""Numerical companions of Proposition 4 and Corollary 5 (Sections 3.2 and 5.3).

    python check_stability.py

Proposition 4 and Corollary 5 are proved in Appendix A. This script answers the questions that the
proofs leave open for the parameter values of the article: does the state lose stability only once
as an amplitude grows, what happens when both amplitudes grow together, and how much do the critical
amplitudes depend on the prescribed coefficients mu_1 and mu_2.
"""
import numpy as np

from threelayer.model import (REFERENCE, REFERENCE_THETA, Coefficients, growth_rate, is_hurwitz,
                              rest_state, stability_margins)
from threelayer.records import reference_table


def stability_changes(theta, c, layer, points=4000):
    """Number of times the stability changes while one amplitude grows and the other is zero.

    The amplitude runs from zero to the upper bound of Corollary 5, beyond which the rest state is
    unstable, so no change is missed at the upper end.
    """
    rest = rest_state(theta, c)
    k1, k2, k3 = theta[:3]
    b = k2 + c.lambda_D
    e = np.array([rest[0] - c.T_eq, rest[1] - theta[4]])
    mu = np.array([c.mu_1, c.mu_2])
    kappa_1 = k1 + k3 + c.omega_1**2 + 3 * c.gamma_1 * e[0]**2
    kappa_2 = k1 + k2 + c.omega_2**2 + 3 * c.gamma_2 * e[1]**2

    other = 1 - layer
    upper_bound = np.sqrt(e[layer]**2 + (b + mu[other] * e[other]**2) / mu[layer])
    stable = []
    for amplitude in np.linspace(0, 1.001 * upper_bound, points):
        d = -mu * e**2
        d[layer] = mu[layer] * (amplitude**2 - e[layer]**2)
        stable.append(is_hurwitz(d[0], d[1], k1, k2, b, kappa_1, kappa_2))
    return int(np.count_nonzero(np.diff(np.array(stable, dtype=int))))


def check_single_change(fits):
    """In Table 1 and in the 60 fits, each amplitude destabilizes the rest state exactly once."""
    vectors = [REFERENCE_THETA, *fits.theta]
    for layer, name in enumerate(("surface", "thermocline")):
        counts = {stability_changes(theta, REFERENCE, layer) for theta in vectors}
        print(f"stability changes along a_{layer + 1} ({name}), {len(vectors)} vectors: {counts}")


def show_restabilization():
    """Parameters for which stability is lost, recovered, and lost again as a_1 grows."""
    theta = np.array([6.8, 0.14, 0.004, 14.103175, 17.8, 34.0, 34.0])
    c = Coefficients(lambda_D=1.8, gamma_1=0.001, omega_1=np.sqrt(0.003), T_eq=19.0, mu_0=1.3728,
                     gamma_2=0.01, omega_2=np.sqrt(0.27), F_S=0.5, mu_1=1.0, mu_2=0.825)
    print("\nexample with several changes: growth rate at a_1 =", end="")
    for a1 in (1.8, 1.9, 1.97, 2.05):
        print(f"  {a1}: {growth_rate(theta, (a1, 0.0), c):+.4f}", end="")
    print(f"\n   number of changes: {stability_changes(theta, c, 0)}")


def show_joint_growth():
    """Two amplitudes below their critical values can destabilize the state together."""
    theta = np.array([1.0, 1.0, 1.0, 3.0, 14.0, 34.0, 34.0])
    c = Coefficients(lambda_D=1.0, gamma_1=0.1, omega_1=1.0, T_eq=20.0, mu_0=2.0, gamma_2=0.1,
                     omega_2=1.0, F_S=0.5, mu_1=1.0, mu_2=1.0)
    a1, a2 = 0.99 * stability_margins(theta, c)[2:]
    print("\nexample at 99% of both critical amplitudes: growth rate "
          f"{growth_rate(theta, (a1, a2), c):+.5f} together, "
          f"{growth_rate(theta, (a1, 0.0), c):+.4f} and {growth_rate(theta, (0.0, a2), c):+.4f} "
          "one at a time")


def check_joint_threshold(fits):
    """Common value of the two amplitudes at which each well-fitted column loses stability."""
    ratios = []
    for theta, margins in zip(fits.theta[fits.well_fitted], fits.margins[fits.well_fitted]):
        smaller = margins[2:].min()
        ratios.append(next(factor for factor in np.linspace(0.3, 1.3, 1001)
                           if growth_rate(theta, (factor * smaller, factor * smaller)) > 1e-10))
    print("\ncommon threshold divided by the smaller critical amplitude, well-fitted columns:")
    print("  ", np.sort(np.round(ratios, 3)))


def check_dependence_on_mu(fits):
    """Critical amplitudes when both van der Pol coefficients are halved or doubled."""
    theta = fits.theta[fits.well_fitted]
    base = fits.margins[fits.well_fitted, 2:]
    print("\nlargest relative change of (a1c, a2c) in the well-fitted columns:")
    for factor in (0.5, 2.0):
        c = REFERENCE._replace(mu_1=factor * REFERENCE.mu_1, mu_2=factor * REFERENCE.mu_2)
        margins = np.array([stability_margins(row, c)[2:] for row in theta])
        print(f"   mu times {factor}: {np.abs(margins / base - 1).max(axis=0).round(3)}")
    excess = fits.margins[fits.well_fitted, 2] - fits.margins[fits.well_fitted, 0]
    print(f"a1c exceeds |e1| by less than one degree in {(excess < 1).sum()} of {len(excess)}")


if __name__ == "__main__":
    table = reference_table()
    check_single_change(table)
    show_restabilization()
    show_joint_growth()
    check_joint_threshold(table)
    check_dependence_on_mu(table)
