"""Statistical comparison of the solvers (Section 4.3 and Section S3).

A sample is a matrix with one row per profile and one column per solver. Rows are blocks: the
solvers are compared within each profile, because most of the spread comes from the profiles.
"""
import numpy as np
from scipy.stats import friedmanchisquare, norm, rankdata, wilcoxon

from .inversion import SOLVERS

SOLVER_NAMES = tuple(SOLVERS)
PAIRS = [(i, j) for i in range(len(SOLVER_NAMES)) for j in range(i)]
TIE_DECIMALS = 6     # values that agree to six decimals count as ties


def friedman(sample):
    """Friedman test of equal performance. Returns (statistic, p-value)."""
    result = friedmanchisquare(*np.round(sample, TIE_DECIMALS).T)
    return result.statistic, result.pvalue


def signed_rank_p_values(sample):
    """Wilcoxon signed-rank test of every pair, with Holm's correction, as a symmetric matrix."""
    sample = np.round(sample, TIE_DECIMALS)
    raw = [wilcoxon(sample[:, i] - sample[:, j]).pvalue for i, j in PAIRS]
    adjusted = np.ones((len(SOLVER_NAMES), len(SOLVER_NAMES)))
    # Holm: the smallest p-value is multiplied by the number of tests, the next one by one less, and
    # so on. The running maximum keeps the adjusted values in the order of the raw ones.
    largest = 0.0
    for rank, test in enumerate(np.argsort(raw)):
        largest = max(largest, min(1.0, raw[test] * (len(PAIRS) - rank)))
        i, j = PAIRS[test]
        adjusted[i, j] = adjusted[j, i] = largest
    return adjusted


def mean_ranks(sample):
    """Mean rank of each solver over the profiles. Rank one is the best."""
    return rankdata(np.round(sample, TIE_DECIMALS), axis=1).mean(axis=0)


def mean_rank_p_values(sample):
    """Comparison of the mean ranks: normal approximation with Bonferroni's correction."""
    profiles, solvers = sample.shape
    ranks = mean_ranks(sample)
    distance = np.abs(ranks[:, None] - ranks[None])
    z = distance / np.sqrt(solvers * (solvers + 1) / (6 * profiles))
    # Two-sided p-values times the number of pairs, solvers * (solvers - 1) / 2.
    return np.minimum(1, solvers * (solvers - 1) * norm.sf(z))
