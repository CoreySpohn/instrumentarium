"""What a NIRCam visit needs from public files: wavefront, response and dither.

Each function takes what is already open, an HDU list, tables or a header, and never a
path. The wavefront and the dither are those of every JWST camera and live in
``jwst_files``.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from optixstuff.spectral import Band, Transmission
from scipy.optimize import nnls

from instrumentarium.jwst_files import WssWavefront, read_wss_wavefront
from instrumentarium.jwst_files import dither_offset as nircam_dither_offset

__all__ = [
    "WssWavefront",
    "nircam_dither_offset",
    "nircam_response",
    "read_wss_wavefront",
]


def nircam_response(
    tables: Mapping[str, tuple[ArrayLike, ArrayLike]],
    band: Band,
    knots_nm: Sequence[float],
) -> tuple[Transmission, tuple[str, ...]]:
    """Multiply throughput tables into the response curve of a filter.

    The product of the tables has far more kinks than a band integral can follow, so
    it is replaced by the line through ``knots_nm`` that is closest to it, in the
    least squares over the wavelengths of all tables.

    For long-wavelength coronagraphy the tables are three: the system throughput of
    the filter as JDox publishes it for imaging
    (``NRCA5_<filter>_system_throughput.txt``), the substrate of the mask
    (``ModA_COM_Substrate_Transmission``, with the STPSF data) and the wedge of the
    stop (``jwst_nircam_lw-lyot_trans_modmean``, of the exposure time calculator).

    Args:
        tables: For each source, by the name it goes by, wavelengths in nm and
            throughput. Each has to cover the knots.
        band: Edges of the filter.
        knots_nm: Wavelengths of the line, increasing, from one edge of the band to
            the other.

    Returns:
        The response, and the names of the tables it was made of.

    Raises:
        ValueError: There is no table, a table does not cover the knots, or the knots
            do not go from edge to edge of the band.
    """
    knots = np.asarray(knots_nm, dtype=np.float64)
    if not tables:
        raise ValueError("a response needs a table")
    if (knots[0], knots[-1]) != (band.low_nm, band.high_nm):
        raise ValueError(f"the knots {knots} do not end at the edges of the band")
    read = {}
    for name, (wavelengths, values) in tables.items():
        w, v = (np.asarray(a, dtype=np.float64) for a in (wavelengths, values))
        if not np.all(np.diff(w) > 0) or w[0] > knots[0] or w[-1] < knots[-1]:
            raise ValueError(f"{name} has to increase and cover {knots[[0, -1]]} nm")
        read[name] = (w, v)
    grid = np.unique(np.concatenate([w for w, _ in read.values()] + [knots]))
    grid = grid[(grid >= knots[0]) & (grid <= knots[-1])]
    product = np.prod([np.interp(grid, w, v) for w, v in read.values()], axis=0)
    hats = np.stack([np.interp(grid, knots, e) for e in np.eye(len(knots))], axis=1)
    # Each wavelength counts by the width it stands for.
    width = np.sqrt(np.gradient(grid))
    values, _ = nnls(hats * width[:, None], product * width)
    return Transmission(knots, values), tuple(read)
