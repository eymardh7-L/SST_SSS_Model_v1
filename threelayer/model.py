"""The three-layer model: vector field, rest state, and stability (Sections 2 and 3).

The state is (T1, T2, T3, S1, S2, S3, U1, U2). T and S are the temperature and the salinity of the
surface layer, the thermocline, and the deep layer; U1 and U2 are the rates of change of T1 and T2,
which behave as coupled van der Pol-Duffing oscillators.

Parameters come in three groups:

    theta         the seven unknowns of the inversion, in the order of PARAMETER_NAMES
    Coefficients  the values held fixed during the inversion (Table 1)
    amplitudes    (a1, a2), the excitation amplitudes of the two oscillators

The amplitudes are kept apart because they do not change the rest state; they only decide whether
it is stable. Temperatures are in degrees Celsius, salinities in PSU, and time in days.
"""
from typing import NamedTuple

import numpy as np
from numba import njit

PARAMETER_NAMES = ("k1", "k2", "k3", "T_deep", "T_ref", "S_deep", "S_ref")


class Coefficients(NamedTuple):
    """Fixed coefficients of the model. Every field is a float, as Numba expects."""

    lambda_D: float  # relaxation of the deep layer, 1/day
    gamma_1: float   # Duffing coefficient of the surface, 1/(degC^2 day^2)
    omega_1: float   # natural frequency of the surface, rad/day
    T_eq: float      # center of the surface oscillator, degC
    mu_0: float      # external thermal forcing, degC/day
    gamma_2: float   # Duffing coefficient of the thermocline
    omega_2: float   # natural frequency of the thermocline
    F_S: float       # surface freshwater flux, PSU/day
    mu_1: float      # van der Pol coefficient of the surface, 1/(degC^2 day)
    mu_2: float      # van der Pol coefficient of the thermocline


# Table 1: reference values.
REFERENCE_THETA = np.array([0.3481, 0.15, 19.969, 3.0, 14.2284, 34.3, 34.4194])
REFERENCE_AMPLITUDES = (5.0, 0.5)
REFERENCE = Coefficients(
    lambda_D=0.02, gamma_1=0.01, omega_1=0.8, T_eq=20.0, mu_0=2.0,
    gamma_2=0.01, omega_2=0.6, F_S=0.5, mu_1=0.05, mu_2=0.03,
)

# Table 2: representative regime, at the Hopf-Hopf point. The two salinity references do not enter
# the thermal equations, so the values of Table 1 are kept.
HOPF_HOPF_THETA = np.array([0.47650658, 2.5845037, 19.35794, 4.178, 14.2284, 34.3, 34.4194])
HOPF_HOPF_AMPLITUDES = (3.0, 1.0)
HOPF_HOPF = Coefficients(
    lambda_D=0.5, gamma_1=0.2, omega_1=4.0, T_eq=20.0, mu_0=2.0,
    gamma_2=0.1, omega_2=1.5, F_S=0.5, mu_1=8.0, mu_2=2.5,
)


# Vector field

def thermal_field(t, state, theta, amplitudes, c=REFERENCE):
    """Right-hand side of the thermal equations for the state (T1, T2, T3, U1, U2)."""
    k1, k2, k3, T_deep, T_ref = theta[:5]
    a1, a2 = amplitudes
    T1, T2, T3, U1, U2 = state
    e1, e2 = T1 - c.T_eq, T2 - T_ref

    dU1 = (c.mu_1 * U1 * (a1**2 - e1**2) - c.gamma_1 * e1**3
           + k1 * (T2 - T1) - k3 * (T1 - T_ref) + c.mu_0 - c.omega_1**2 * e1)
    dU2 = (c.mu_2 * U2 * (a2**2 - e2**2) - c.gamma_2 * e2**3
           + k1 * (T1 - T2) - k2 * (T2 - T3) - c.omega_2**2 * e2)
    dT3 = k2 * (T2 - T3) - c.lambda_D * (T3 - T_deep)
    return np.array([U1, U2, dT3, dU1, dU2])


def salinity_field(salinity, theta, c=REFERENCE):
    """Right-hand side of the salinity equations. They are linear and contain no temperature."""
    k1, k2, k3, _, _, S_deep, S_ref = theta
    S1, S2, S3 = salinity
    return np.array([
        c.F_S - k1 * (S1 - S2),
        k1 * (S1 - S2) - k2 * (S2 - S3) - k3 * (S2 - S_ref),
        k2 * (S2 - S3) - c.lambda_D * (S3 - S_deep),
    ])


def vector_field(t, state, theta, amplitudes, c=REFERENCE):
    """Right-hand side of the full system (1). `state` may be a matrix with one column per run."""
    T1, T2, T3, S1, S2, S3, U1, U2 = state
    dT1, dT2, dT3, dU1, dU2 = thermal_field(t, (T1, T2, T3, U1, U2), theta, amplitudes, c)
    dS1, dS2, dS3 = salinity_field((S1, S2, S3), theta, c)
    return np.array([dT1, dT2, dT3, dS1, dS2, dS3, dU1, dU2])


# Rest state

@njit(cache=True)
def _surface_temperature(T2, k1, k3, T_ref, c):
    """Solve the surface balance, equation (3), for T1 when T2 is given.

    In terms of e = T1 - T_eq the balance is the cubic e^3 + p e + q = 0 with p > 0, which has a
    single real root. Cardano's formula gives it; the sign in front of the square root is the one
    that adds two numbers of equal sign, and two Newton steps remove the remaining rounding error.
    """
    p = (c.omega_1 * c.omega_1 + k1 + k3) / c.gamma_1
    q = -(k1 * (T2 - c.T_eq) - k3 * (c.T_eq - T_ref) + c.mu_0) / c.gamma_1
    root = np.sqrt(q * q / 4 + p**3 / 27)
    u = -q / 2 + root if q < 0 else -q / 2 - root
    u = np.sign(u) * abs(u) ** (1 / 3.0)
    e = u - p / (3 * u) if u != 0 else 0.0
    for _ in range(2):
        e -= (e**3 + p * e + q) / (3 * e * e + p)
    return c.T_eq + e


@njit(cache=True)
def rest_state(theta, c):
    """Rest state (T1, T2, T3, S1, S2, S3).

    With T1 from the surface balance and T3 from the deep balance, the thermocline balance becomes a
    strictly decreasing function G(T2), so its zero is unique (Proposition 3). Newton's method finds
    it; a step that leaves the current bracket is replaced by a bisection.
    """
    k1, k2, k3, T_deep, T_ref, S_deep, S_ref = (
        theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6])
    exchange = k2 * c.lambda_D / (k2 + c.lambda_D)  # thermocline to deep reservoir, through layer 3

    T2 = T_ref
    low, high = -200.0, 300.0
    for _ in range(200):
        T1 = _surface_temperature(T2, k1, k3, T_ref, c)
        e1, e2 = T1 - c.T_eq, T2 - T_ref
        G = (-c.gamma_2 * e2**3 + k1 * (T1 - T2) - exchange * (T2 - T_deep)
             - c.omega_2 * c.omega_2 * e2)
        if G > 0:
            low = T2
        else:
            high = T2
        dT1_dT2 = k1 / (3 * c.gamma_1 * e1 * e1 + c.omega_1 * c.omega_1 + k1 + k3)
        slope = (-3 * c.gamma_2 * e2 * e2 + k1 * (dT1_dT2 - 1) - exchange
                 - c.omega_2 * c.omega_2)
        new = T2 - G / slope
        if not (low < new < high):
            new = 0.5 * (low + high)
        converged = abs(new - T2) < 1e-13 * (1 + abs(T2))
        T2 = new
        if converged:
            break

    T1 = _surface_temperature(T2, k1, k3, T_ref, c)
    T3 = (k2 * T2 + c.lambda_D * T_deep) / (k2 + c.lambda_D)
    # The salinities are explicit (Section 4.2).
    S2 = (c.F_S + exchange * S_deep + k3 * S_ref) / (exchange + k3)
    S3 = (k2 * S2 + c.lambda_D * S_deep) / (k2 + c.lambda_D)
    S1 = S2 + c.F_S / k1
    return np.array([T1, T2, T3, S1, S2, S3])


# Stability of the rest state

def thermal_jacobian(theta, amplitudes, c=REFERENCE):
    """Matrix A of equation (5): the thermal equations linearized at the rest state."""
    theta = np.asarray(theta, float)
    k1, k2, k3, _, T_ref = theta[:5]
    T1, T2 = rest_state(theta, c)[:2]
    e1, e2 = T1 - c.T_eq, T2 - T_ref
    kappa_1 = k1 + k3 + c.omega_1**2 + 3 * c.gamma_1 * e1**2
    kappa_2 = k1 + k2 + c.omega_2**2 + 3 * c.gamma_2 * e2**2
    d1 = c.mu_1 * (amplitudes[0]**2 - e1**2)
    d2 = c.mu_2 * (amplitudes[1]**2 - e2**2)
    return np.array([
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, k2, -(k2 + c.lambda_D), 0.0, 0.0],
        [-kappa_1, k1, 0.0, d1, 0.0],
        [k1, -kappa_2, k2, 0.0, d2],
    ])


def growth_rate(theta, amplitudes, c=REFERENCE):
    """Largest real part of the eigenvalues of A. The rest state is stable when it is negative."""
    return np.linalg.eigvals(thermal_jacobian(theta, amplitudes, c)).real.max()


@njit(cache=True)
def is_hurwitz(d1, d2, k1, k2, b, kappa_1, kappa_2):
    """Routh-Hurwitz test on the coefficients p1, ..., p5 of the characteristic polynomial (A.1)."""
    p1 = b - d1 - d2
    p2 = kappa_1 + kappa_2 + d1 * d2 - b * (d1 + d2)
    p3 = b * (kappa_1 + kappa_2 + d1 * d2) - k2 * k2 - d1 * kappa_2 - d2 * kappa_1
    p4 = (kappa_1 * kappa_2 - k1 * k1 - d1 * (kappa_2 * b - k2 * k2) - d2 * kappa_1 * b)
    p5 = kappa_1 * kappa_2 * b - kappa_1 * k2 * k2 - k1 * k1 * b
    H2 = p1 * p2 - p3
    H3 = p3 * H2 - p1 * (p1 * p4 - p5)
    H4 = p4 * H3 - p5 * (p2 * H2 - (p1 * p4 - p5))
    return p1 > 0 and H2 > 0 and H3 > 0 and H4 > 0 and p5 > 0


@njit(cache=True)
def critical_amplitude(theta, c, layer, other_amplitude=0.0):
    """Critical amplitude of one oscillator, equation (6).

    `layer` is 0 for the surface and 1 for the thermocline. The definition sets the amplitude of the
    other oscillator to zero; `other_amplitude` allows other values, which is how the boundary of
    the stable region in Figure 2(a) is traced.

    The bisection runs over d = mu (a^2 - e^2), the friction coefficient of the layer. Corollary 5
    gives the bracket: the state is stable at a = 0 and unstable once d1 + d2 reaches b.
    """
    rest = rest_state(theta, c)
    k1, k2, k3 = theta[0], theta[1], theta[2]
    b = k2 + c.lambda_D
    e = (rest[0] - c.T_eq, rest[1] - theta[4])
    mu = (c.mu_1, c.mu_2)
    kappa_1 = k1 + k3 + c.omega_1**2 + 3 * c.gamma_1 * e[0]**2
    kappa_2 = k1 + k2 + c.omega_2**2 + 3 * c.gamma_2 * e[1]**2

    d = np.array([mu[0] * (other_amplitude**2 - e[0]**2), mu[1] * (other_amplitude**2 - e[1]**2)])
    low = -mu[layer] * e[layer]**2
    high = 2 * b - min(d[1 - layer], 0.0)
    for _ in range(200):
        middle = 0.5 * (low + high)
        d[layer] = middle
        if is_hurwitz(d[0], d[1], k1, k2, b, kappa_1, kappa_2):
            low = middle
        else:
            high = middle
    return np.sqrt(max(0.0, high / mu[layer] + e[layer]**2))


def stability_margins(theta, c=REFERENCE):
    """Return (|e1|, |e2|, a1c, a2c): the anomalies at rest and the two critical amplitudes."""
    theta = np.asarray(theta, float)
    rest = rest_state(theta, c)
    return np.array([
        abs(rest[0] - c.T_eq),
        abs(rest[1] - theta[4]),
        critical_amplitude(theta, c, 0),
        critical_amplitude(theta, c, 1),
    ])
