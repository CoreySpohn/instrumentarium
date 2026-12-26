"""What a NIRCam visit needs from public files: wavefront, response and dither.

Each function takes what is already open, an HDU list, tables or a header, and never a
path.

**The wavefront.** The telescope team measures the wavefront every few days and
publishes each measurement in MAST. Its ``RESULT_PHASE`` is an OPD in microns over the
whole pupil, seen at one field point of NIRCam, and it holds the error of the camera
and of the telescope there. STPSF turns it into the telescope at another field point:
take off the camera's error at the sensing point and the telescope's own dependence on
the field between the two points. :func:`read_wss_wavefront` does the same and needs no
STPSF, only three of its data files.

The measurement has the sign of STPSF's OPD, where a positive value is a wavefront that
runs ahead. This library counts path, so the sign is turned over here, as for the maps
of a bundle.
"""

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from hwoutils.constants import arcmin2arcsec, deg2arcsec, nm2m, um2m
from hwoutils.conversions import arcsec_to_mas
from hwoutils.map_coordinates import map_coordinates
from numpy.typing import ArrayLike
from optixstuff.spectral import Band, Transmission
from physicaloptix.elements.modes import noll_zernike
from scipy.optimize import nnls

from instrumentarium.nircam import _stpsf_opd_m_to_nm

__all__ = [
    "WssWavefront",
    "nircam_dither_offset",
    "nircam_response",
    "read_wss_wavefront",
]

# The width of the square that the maps cover, the circle around the primary mirror
# (JWST_CIRCUMSCRIBED_DIAMETER of STPSF).
_MAP_WIDTH_M = 6.603464
# (V2, V3) in arcsec of the field points that sense the wavefront, V2Ref and V3Ref of
# the SIAF (PRDOPSSOC-072).
_SENSING_V2V3 = {
    "NRCA3_FP1": (69.555354, -515.813010),
    "NRCA1_FP6": (95.449438, -503.021867),
}
# Goes up when the same files give another map. A value learned with maps of one version
# does not fit those of another.
_WSS_READER = "read_wss_wavefront 2"
_ARCSEC_PER = {"degrees": deg2arcsec, "arcmin": arcmin2arcsec, "arcsec": 1.0}
_METERS_PER = {"m": 1.0, "meter": 1.0, "um": um2m, "micron": um2m, "nm": nm2m}


def _measured_middle(side):
    """Return the row and column of ``RESULT_PHASE`` on the axis of the telescope.

    It is cell 127 of 256, counted from 0, and not the middle of the array. The lit
    cells of both maps are the same left to right about 127.0, and lie best on the STPSF
    pupil with its middle at row 127.06 and column 127.01. A file that was mirrored has
    it at cell 128.
    """
    return side / 2 - 1


def _camera_middle(side, aperture):
    """Return the row and column of a target phase map on the axis of the telescope.

    The two files were made from 256 cells in two ways. In that of NRCA3_FP1 every
    fourth pixel is a cell, and its disk is the same on all sides about pixel 512 of
    1024, to 0.04 of one. That of NRCA1_FP6 has the first and last cells at the ends,
    and its disk lies about 511.5, the middle of the array.
    """
    return side / 2 if aperture == "NRCA3_FP1" else (side - 1) / 2


class WssWavefront(NamedTuple):
    """The wavefront of the telescope at one field point, from one measurement.

    Attributes:
        opd_nm: Accumulated optical path on the pupil grid, in the convention of
            ``NIRCamInputs``. Without the camera, which ``NIRCamInputs.si_opd_nm``
            holds.
        date_obs: When the measurement was taken, DATE-OBS of the file.
        aperture: The field point that measured it.
        reader: What made it from the files, with a version. ``read_wss_wavefront``
            fills it in. It is one of the ``readers`` for which a
            ``coronagraphoto.Logbook`` asks.
    """

    opd_nm: np.ndarray
    date_obs: str
    aperture: str
    reader: str = ""


def read_wss_wavefront(
    wss: Any,
    *,
    camera_at_sensing: Any,
    field_table: Any,
    v2v3_arcsec: tuple[float, float],
    n_pupil: int,
    pixel_m: float,
) -> WssWavefront:
    """Read a measured wavefront and move it to the field point of an observation.

    Args:
        wss: The HDU list of a wavefront file of MAST
            (``R<date>-NRCA3_FP1-<n>.fits``), for the date of the observation.
        camera_at_sensing: The HDU list of the camera's own error at the sensing
            point, the target phase map that STPSF ships, in the unit of its
            ``BUNIT``. There is one for each sensing point, and it has to name its own
            in ``APERNAME``.
        field_table: The HDU list of ``field_dep_table_nircam.fits`` of STPSF, the
            dependence of the telescope on the field point.
        v2v3_arcsec: Field point of the observation: V2Ref and V3Ref of its aperture
            in the SIAF.
        n_pupil: Side of the pupil grid of ``NIRCamInputs``.
        pixel_m: Pixel of that grid. The grid is centered on the pupil.

    Returns:
        The wavefront. Read its four fields by name, including ``reader``.

    Raises:
        ValueError: The sensing point of the file is not one of the two that are
            known, the lit cells of the map lie elsewhere than in the files that are
            known, as in one that was mirrored, the camera's map is that of another
            point or does not name its point or a known unit, or the field table has a
            basis that is not read here.
    """
    primary = wss[0].header
    aperture = primary.get("APERNAME")
    if aperture not in _SENSING_V2V3:
        raise ValueError(f"unknown sensing point in APERNAME: {aperture!r}")
    seen_at = camera_at_sensing[0].header.get("APERNAME")
    if seen_at is None:
        raise ValueError(
            "the map of the camera's error does not say in APERNAME at which sensing "
            f"point it was made, so nobody knows whether it belongs to {aperture}"
        )
    if seen_at != aperture:
        raise ValueError(f"the camera's error is that at {seen_at}, not at {aperture}")
    unit = camera_at_sensing[0].header.get("BUNIT")
    if unit not in _METERS_PER:
        raise ValueError(f"the map of the camera's error has the unit {unit!r}")
    x = (np.arange(n_pupil) - (n_pupil - 1) / 2) * pixel_m
    xx, yy = np.meshgrid(x, x)
    result = np.asarray(wss["RESULT_PHASE"].data)
    camera = np.asarray(camera_at_sensing[0].data)
    middle = _measured_middle(len(result))
    _require_place(result != 0, middle)
    measured = _sample(_filled(result), x, middle) * um2m
    camera = (
        _sample(camera, x, _camera_middle(len(camera), aperture)) * _METERS_PER[unit]
    )
    field = _field_term_m(field_table, v2v3_arcsec, xx, yy) - _field_term_m(
        field_table, _SENSING_V2V3[aperture], xx, yy
    )
    lit = _sample(np.float64(result != 0), x, middle) > 0
    opd_m = np.where(lit, measured - camera + field, 0.0)
    opd_nm = np.asarray(_stpsf_opd_m_to_nm(opd_m))
    return WssWavefront(opd_nm, str(primary["DATE-OBS"]), aperture, _WSS_READER)


def _require_place(lit, middle):
    """Refuse a map whose lit columns are not the same on both sides of its middle."""
    columns = np.flatnonzero(lit.any(axis=0))
    if not columns.size or abs((columns[0] + columns[-1]) / 2 - middle) > 0.25:
        found = f"{columns[0]} to {columns[-1]}" if columns.size else "none"
        raise ValueError(
            f"the lit columns of the measured map are {found}, and in the files that "
            f"are known their middle is {middle:g}: this one was mirrored, cut or "
            "sampled again, so nobody knows where it lies on the pupil"
        )


def _sample(array, x_m, middle):
    """Cubic interpolation of a map at ``x_m`` from its middle on both axes."""
    at = x_m / (_MAP_WIDTH_M / array.shape[0]) + middle
    rows, columns = np.meshgrid(at, at, indexing="ij")
    return np.asarray(
        map_coordinates(np.float64(array), (rows, columns), order=3, mode="nearest"),
        dtype=np.float64,
    )


def _filled(opd, passes=3):
    """Give the dark cells around the segments the mean of their lit neighbours."""
    opd, known = np.float64(opd), np.asarray(opd) != 0
    for _ in range(passes):
        padded, weight = (np.pad(a, 1) for a in (np.where(known, opd, 0.0), known * 1))
        total, count = (
            sum(np.roll(a, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1))[
                1:-1, 1:-1
            ]
            for a in (padded, weight)
        )
        new = ~known & (count > 0)
        opd = np.where(new, total / np.maximum(count, 1), opd)
        known = known | new
    return opd


def _field_term_m(table, v2v3_arcsec, xx_m, yy_m):
    """The telescope's own wavefront at a field point, in m, without piston and tilt.

    The table holds, for each Noll mode, the coefficients of a Legendre series in the
    two field angles (STPSF, ``OTE_Linear_Model_WSS``).
    """
    header = table[0].header
    if (header["WFBASIS"], header["FIEBASIS"]) != (
        "Noll Zernikes",
        "Legendre Polynomials",
    ):
        raise ValueError("the field table has a basis that is not read here")
    unit = _ARCSEC_PER[header["FANGUNIT"]]
    place = []
    for value, axis, edge in zip(v2v3_arcsec, ("2", "3"), "XY", strict=True):
        angle = header[f"V{axis}SIGN"] * (value - header[f"V{axis}ORIGIN"] * unit)
        # The range of the table is in arcmin whatever the unit of its origin is.
        low, high = (
            header[f"{end}{edge}FIE"] * arcmin2arcsec for end in ("MIN", "MAX")
        )
        if not low <= angle <= high:
            raise ValueError(f"field angle {angle} outside [{low}, {high}] arcsec")
        place.append((2 * angle - low - high) / (high - low))
    order = int(header["FIEORDER"])
    in_x, in_y = (np.polynomial.legendre.legvander(p, order)[0] for p in place)
    terms = np.array(
        [in_y[i - k] * in_x[k] for i in range(order + 1) for k in range(i + 1)]
    )
    data = table[2].data
    n_field = int(header["NCOEFFIE"])
    rho = np.hypot(xx_m, yy_m) / (_MAP_WIDTH_M / 2)
    theta = np.arctan2(yy_m, xx_m)
    total = np.zeros_like(rho)
    for z in range(3, int(header["NCOEFWF"])):
        coefficient = np.dot(data.field(z)[:n_field], terms[:n_field])
        total += coefficient * noll_zernike(z + 1, rho, theta)
    return np.where(rho <= 1, total, 0.0) * _METERS_PER[header["OPDUNIT"]]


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


def nircam_dither_offset(header: Mapping[str, Any]) -> tuple[float, float]:
    """Return where the commanded dither put the star, on the axes of the detector.

    XOFFSET and YOFFSET are arcseconds in the ideal frame of the aperture, the place of
    the target from the start of its pattern (the SIAF has ideal +x along the columns
    and ideal +y along the rows for the long-wavelength coronagraphs). The result is
    the start value of ``Pointing.offset_mas`` and of ``pointing_offset_mas`` of
    ``read_nircam_frame``. The error of the target acquisition is not in it, so a fit
    should leave the pointing free.

    Args:
        header: The primary header of the file.

    Returns:
        (x, y) in mas.
    """
    x, y = (arcsec_to_mas(float(header[f"{axis}OFFSET"])) for axis in "XY")
    return x, y
