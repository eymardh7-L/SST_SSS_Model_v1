"""Argo profiles: quality control and layer means (Section 4.1)."""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.io import netcdf_file

PROFILE_FILE = Path(__file__).resolve().parents[1] / "data" / "20190101_prof.nc"

TAU_1, TAU_2 = 50.0, 800.0    # interfaces of the layers, dbar (one dbar is taken as one meter)
MINIMUM_LEVELS = 10           # levels that a profile must keep after quality control
GOOD_FLAGS = (b"1", b"2")     # Argo quality flags "good" and "probably good"
FILL_VALUE = 9e4              # Argo writes 99999 where there is no measurement


class Profile(NamedTuple):
    """One profile after quality control, sorted by pressure."""

    latitude: float
    longitude: float
    layer_means: np.ndarray   # (T1, T2, T3, S1, S2, S3), the target of the inversion
    pressure: np.ndarray
    temperature: np.ndarray
    salinity: np.ndarray


def layer_masks(depth):
    """Boolean masks of the surface layer, the thermocline, and the deep layer."""
    return [depth <= TAU_1, (depth > TAU_1) & (depth <= TAU_2), depth > TAU_2]


def read_profiles(use_flags=True, path=PROFILE_FILE):
    """Read the netCDF file and return the usable profiles as {index: Profile}.

    Profiles in adjusted or delayed mode have calibrated fields, which are preferred over the
    original ones. A level is kept when pressure, temperature, and salinity all carry a good flag.
    With `use_flags=False` the flags are ignored, which tells how many profiles they reject.
    """
    with netcdf_file(path, "r", mmap=False) as file:
        data = {name: variable[:] for name, variable in file.variables.items()}

    retained = {}
    for index in range(len(data["LATITUDE"])):
        adjusted = use_flags and data["DATA_MODE"][index] in (b"A", b"D")
        suffix = "_ADJUSTED" if adjusted else ""
        columns, keep = [], True
        for name in ("PRES", "TEMP", "PSAL"):
            values = data[name + suffix][index].astype(float)
            values[values > FILL_VALUE] = np.nan
            columns.append(values)
            keep = keep & np.isfinite(values)
            if use_flags:
                keep = keep & np.isin(data[name + suffix + "_QC"][index], GOOD_FLAGS)
        if keep.sum() < MINIMUM_LEVELS:
            continue

        pressure, temperature, salinity = (values[keep] for values in columns)
        order = np.argsort(pressure)
        pressure, temperature, salinity = pressure[order], temperature[order], salinity[order]
        layers = layer_masks(pressure)
        if not all(layer.any() for layer in layers):
            continue

        means = [temperature[layer].mean() for layer in layers]
        means += [salinity[layer].mean() for layer in layers]
        retained[index] = Profile(float(data["LATITUDE"][index]), float(data["LONGITUDE"][index]),
                                  np.array(means), pressure, temperature, salinity)
    return retained


@lru_cache(maxsize=1)
def argo_profiles():
    """The 60 profiles used in the article. The file is read once per process."""
    return read_profiles()
