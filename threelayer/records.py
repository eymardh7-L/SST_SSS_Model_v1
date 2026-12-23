"""Stored records of the experiments, and the table of reference fits built from them.

Every experiment writes one JSON file in results/, with one line per profile. The figures and the
tables of the article are computed from these files.
"""
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .inversion import misfit
from .model import stability_margins
from .profiles import argo_profiles

RESULTS_FOLDER = Path(__file__).resolve().parents[1] / "results"


def save_record(record, path):
    """Write {index: entry} as JSON, one entry per line so that changes are easy to compare."""
    lines = [f'"{index}": {json.dumps(entry)}' for index, entry in sorted(record.items())]
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")


@lru_cache(maxsize=None)
def load_record(name):
    """Read results/<name>.json as {index: entry}. Each file is read once per process."""
    text = (RESULTS_FOLDER / f"{name}.json").read_text(encoding="utf-8")
    return {int(index): entry for index, entry in json.loads(text).items()}


@lru_cache(maxsize=1)
def reference_table():
    """The reference fits as arrays, with one row per profile in the order of `index`.

    `well_fitted` marks the columns whose temperature error is at most one degree, the only ones for
    which the article reports stability margins. `fresher_surface` marks the columns whose surface
    is fresher than the thermocline, which the model cannot reproduce with a positive F_S.
    """
    profiles = argo_profiles()
    fits = load_record("reference_fits")
    index = sorted(fits)
    observed = np.array([profiles[i].layer_means for i in index])
    theta = np.array([fits[i]["parameters"] for i in index])
    errors = np.array([misfit(row, target) for row, target in zip(theta, observed)])
    return SimpleNamespace(
        index=index,
        latitude=np.array([profiles[i].latitude for i in index]),
        observed=observed,
        theta=theta,
        cost=np.array([fits[i]["cost"] for i in index]),
        rmse_T=errors[:, 0],
        rmse_S=errors[:, 1],
        margins=np.array([stability_margins(row) for row in theta]),
        well_fitted=errors[:, 0] <= 1.0,
        fresher_surface=observed[:, 3] <= observed[:, 4],
    )
