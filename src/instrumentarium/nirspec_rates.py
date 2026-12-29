"""Compare a predicted charge image with native NIRSpec detector slopes."""

from pathlib import Path
from typing import Any

import numpy as np
from chargedup import InterpixelCapacitance
from jaxtyping import Array, ArrayLike

from instrumentarium.jwst_files import open_slope_file
from instrumentarium.nircam_flags import NIRCAM_FLAGS

# The JWST pixel bit numbers are common to the cameras. The selection is not.
_DO_NOT_USE = 1 << NIRCAM_FLAGS["DO_NOT_USE"]
RATE_REJECT = _DO_NOT_USE | sum(
    1 << NIRCAM_FLAGS[name]
    for name in (
        "NON_SCIENCE",
        "DEAD",
        "HOT",
        "LOW_QE",
        "NO_SAT_CHECK",
        "UNRELIABLE_DARK",
        "UNRELIABLE_SLOPE",
        "REFERENCE_PIXEL",
    )
)


def rate_pixels(
    path: str | Path, *, reject_bits: int = RATE_REJECT
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read one NRS1 or NRS2 rate image in DN/s.

    Args:
        path: The pipeline rate FITS file, before flat correction.
        reject_bits: Pixel DQ mask. DO_NOT_USE always excludes the pixel.
            SATURATED alone leaves a usable partial ramp by default.

    Returns:
        Rates, diagonal inverse variances and merged primary and SCI headers.
        Rejected pixels have zero rate and weight.
    """
    planes, header = open_slope_file(path)
    rate = planes["sci"]
    if rate.ndim != 2 or header.get("DETECTOR") not in ("NRS1", "NRS2"):
        raise ValueError("expected one NIRSpec detector image")
    if header.get("BUNIT") != "DN/s":
        raise ValueError("expected a rate in DN/s")
    if any(planes[k].shape != rate.shape for k in ("dq", "var_poisson", "var_rnoise")):
        raise ValueError("expected the same shape for all rate planes")
    photons, read = planes["var_poisson"], planes["var_rnoise"]
    variance = np.add(photons, read, dtype=np.float64)
    good = (planes["dq"].astype(np.int64) & (reject_bits | _DO_NOT_USE)) == 0
    good &= np.isfinite(rate) & np.isfinite(variance) & (variance > 0)
    # A negative median rate has its photon variance clipped to zero.
    good &= (photons > 0) & (read >= 0)
    weight = np.divide(1.0, variance, out=np.zeros_like(variance), where=good)
    return np.where(good, rate, 0.0), weight, header


def predicted_rate(
    electrons: ArrayLike, exposure_s: float, gain_e_per_dn: float, kernel: ArrayLike
) -> Array:
    """Convert native pixel charge to DN/s before applying the data mask.

    Supply a unit-sum forward response or [[1.0]] for charge already coupled.
    Pad a cutout with half the kernel width of surrounding charge on each side.
    """
    scale = np.asarray([exposure_s, gain_e_per_dn], dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("exposure time and gain must be positive finite scalars")
    response = InterpixelCapacitance.from_kernel(kernel)
    return response.couple(electrons) / float(scale.prod())
