"""Synthetic profiles and the noise model (Appendix B)."""
import numpy as np

from .model import REFERENCE, REFERENCE_AMPLITUDES, REFERENCE_THETA, rest_state, vector_field
from .profiles import layer_masks

DEPTH = np.linspace(0.0, 2000.0, 200)   # vertical grid of the synthetic profiles, m
CORRELATION_LENGTH = 12.0               # vertical correlation length of the noise, m

# Factor of the correlation matrix exp(-|z_i - z_j| / l). Multiplied by independent normal numbers
# it gives correlated ones. The small diagonal term keeps the matrix numerically positive definite.
_CORRELATION = np.exp(-np.abs(DEPTH[:, None] - DEPTH[None]) / CORRELATION_LENGTH)
_FACTOR = np.linalg.cholesky(_CORRELATION + 1e-10 * np.eye(DEPTH.size))

# Decay of the noise amplitude with depth.
_ENVELOPE_T = 0.6 * np.exp(-DEPTH / 250) + 0.4 * np.exp(-DEPTH / 25)
_ENVELOPE_S = 0.5 * np.exp(-DEPTH / 250) + 0.5 * np.exp(-DEPTH / 25)

# Layer values that the affine maps assign to the rest state of Table 1, and their slopes.
TARGETS = np.array([20.0, 12.0, 3.0, 34.0, 34.3, 34.57])
SLOPES = np.array([0.3, 0.4, 0.3, 0.8, 0.5, 0.3])


def _random_integer(rng, low, high):
    """Integer in [low, high). NumPy names this method differently in its two generator classes."""
    if isinstance(rng, np.random.Generator):
        return rng.integers(low, high)
    return rng.randint(low, high)


def depth_noise(rng):
    """One realization of the noise of temperature and salinity on the grid DEPTH.

    It is the sum of a correlated part that decays with depth and of a few spikes, which stand for
    intermittent mixing events. A spike has the same sign in temperature and in salinity.
    """
    size = DEPTH.size
    noise_T = 2.5 * (_FACTOR @ rng.standard_normal(size)) * _ENVELOPE_T
    noise_S = 0.6 * (_FACTOR @ rng.standard_normal(size)) * _ENVELOPE_S

    for _ in range(rng.poisson(0.06 * size)):
        near_surface = rng.random() < 0.8
        center = _random_integer(rng, 0, int(0.35 * size) if near_surface else size)
        width = _random_integer(rng, 2, 10)
        points = slice(max(0, center - width // 2), min(size, center + width // 2))
        decay = np.exp(-DEPTH[center] / 150)
        sign = rng.choice([-1, 1])
        noise_T[points] += sign * 2 * decay * rng.exponential(0.5)
        noise_S[points] += sign * 0.4 * decay * rng.exponential(0.5)
    return noise_T, noise_S


def layer_noise(rng):
    """The noise averaged over the three layers, in the order (T1, T2, T3, S1, S2, S3)."""
    noise_T, noise_S = depth_noise(rng)
    layers = layer_masks(DEPTH)
    return np.array([noise_T[layer].mean() for layer in layers]
                    + [noise_S[layer].mean() for layer in layers])


def smooth_profile(layer_values):
    """Join six layer values into smooth profiles of temperature and salinity on the grid DEPTH."""
    upper = 0.5 * (1 + np.tanh((100 - DEPTH) / 25))    # w1: one in the surface layer, zero below
    middle = 0.5 * (1 + np.tanh((500 - DEPTH) / 70))   # w2: one in the thermocline, zero below
    decay = np.exp(-np.maximum(DEPTH - 500, 0) / 800)

    curves = []
    for (surface, thermocline, deep), bottom in ((layer_values[:3], 3.0),
                                                 (layer_values[3:], 34.57)):
        below = deep * decay + bottom * (1 - decay)
        curves.append(upper * surface + (1 - upper) * (middle * thermocline + (1 - middle) * below))
    return curves


def noisy_profile(layer_values, rng):
    """A smooth profile plus one realization of the noise. Returns (temperature, salinity)."""
    temperature, salinity = smooth_profile(layer_values)
    noise_T, noise_S = depth_noise(rng)
    return temperature + noise_T, salinity + noise_S


def stochastic_ensemble(noise_levels, rng, realizations=10, days=200.0, step=2e-4):
    """Integrate system (1) with additive noise by the Euler-Maruyama scheme.

    All the runs advance together as the columns of one matrix. Returns the final states as an array
    of shape (noise level, realization, 8).
    """
    # Standard deviation of the noise in (T1, T2, T3, S1, S2, S3, U1, U2), per unit of sigma_base.
    intensity = np.array([1.5, 1.0, 0.3, 1.2, 0.8, 0.2, 0.0, 0.0])[:, None]
    initial_mean = np.array([20.5, 14.5, 4.0, 34.42, 34.40, 34.30, 0.0, 0.0])[:, None]
    initial_spread = np.array([1.5, 0.8, 0.2, 0.4, 0.15, 0.05, 0.0, 0.0])[:, None]

    runs = realizations * len(noise_levels)
    amplitude = np.repeat(noise_levels, realizations)[None] * intensity * np.sqrt(step)
    state = initial_mean + initial_spread * rng.standard_normal((8, runs))
    for _ in range(int(round(days / step))):
        drift = vector_field(0, state, REFERENCE_THETA, REFERENCE_AMPLITUDES)
        state = state + drift * step + amplitude * rng.standard_normal(state.shape)
    return state.T.reshape(len(noise_levels), realizations, 8)


def map_to_targets(layer_values):
    """Affine maps of Appendix B, which send the rest state of Table 1 to TARGETS."""
    return TARGETS + SLOPES * (layer_values - rest_state(REFERENCE_THETA, REFERENCE))
