"""What the public files of JWST hold for every camera: wavefront, pixel and slopes.

**The wavefront.** The telescope team measures the wavefront every few days and
publishes each measurement in MAST. Its ``RESULT_PHASE`` is an OPD in microns over the
whole pupil, seen at one field point of NIRCam, and it holds the error of the camera
and of the telescope there. STPSF turns it into the telescope at another field point:
take off the camera's error at the sensing point and the telescope's own dependence on
the field between the two points. :func:`read_wss_wavefront` does the same and needs no
STPSF, only two of its data files: the target phase map of the sensing point and the
field table of NIRCam. For another camera it also needs the field table of that camera.

The measurement has the sign of STPSF's OPD, where a positive value is a wavefront that
runs ahead. This library counts path, so the sign is turned over here, as for the maps
of a bundle.
"""

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcmin2arcsec, deg2arcsec, m2nm, nm2m, um2m
from hwoutils.conversions import arcsec_to_mas
from hwoutils.map_coordinates import map_coordinates
from physicaloptix.elements.modes import noll_zernike

__all__ = [
    "WssComponents",
    "WssWavefront",
    "dither_offset",
    "open_slope_file",
    "pixel_basis",
    "read_ote_opd_nm",
    "read_pupil",
    "read_wss_wavefront",
    "roll_deg",
    "wss_components",
]

_NO_SHEAR = 1e-6  # tol: algorithm, a matrix made of two scales and a rotation
# The width of the square that the maps cover, the circle around the primary mirror
# (JWST_CIRCUMSCRIBED_DIAMETER of STPSF).
_MAP_WIDTH_M = 6.603464
# (V2, V3) in arcsec of the field points that sense the wavefront, V2Ref and V3Ref of
# the SIAF (PRDOPSSOC-072).
_SENSING_V2V3 = {
    "NRCA3_FP1": (69.555354, -515.813010),
    "NRCA1_FP6": (95.449438, -503.021867),
}
# Centers of the mirror's segments in (V2, V3), in halves of the spacing: A1 to A6, then
# B1, C1, B2, C2 and so on, which is the order of the labels 1 to 18 in PUPIL_MASK.
_SPACING_M = 1.32
_INNER = [(0, 2), (2, 1), (2, -1), (0, -2), (-2, -1), (-2, 1)]
_OUTER = [(0, 4), (2, 3), (4, 2), (4, 0), (4, -2), (2, -3)]
_CENTERS = np.array([*_INNER, *_OUTER, *(-np.array(_OUTER))]) * (
    _SPACING_M / 2 * np.array([np.sqrt(3) / 2, 1])
)
# Seen along the light the segments at the corners, C1 to C6, are a little smaller. The
# gaps around them lie 2 to 3.5 mm nearer to their centers than halfway.
_IS_CORNER = np.isin(np.arange(1, len(_CENTERS) + 1), (8, 10, 12, 14, 16, 18))
_CORNER_GAP_M = 0.0025
# Of the cells of the known files 99 in 100 carry the label of the nearest center, and
# at most 21 in 100 if the array is reversed or transposed.
_LABELS_AGREE = 0.95  # tol: geometry, share of the cells
# Goes up when the same files give another map. A value learned with maps of one version
# does not fit those of another.
_WSS_READER = "read_wss_wavefront 3"
_ARCSEC_PER = {"degrees": deg2arcsec, "arcmin": arcmin2arcsec, "arcsec": 1.0}
_METERS_PER = {"m": 1.0, "meter": 1.0, "um": um2m, "micron": um2m, "nm": nm2m}

# Mean focus of the telescope over the field of each camera, which was set at its best
# focus (STPSF 2.1.0, ``OTE_Linear_Model_WSS``). In the sign of the field tables.
_FOCUS_NM = {
    "nircam": -11.399957391866572,
    "niriss": -31.412664805859624,
    "nirspec": -31.469227175636576,
}
_PUPIL_SCALE_RTOL = 1e-10  # tol: algorithm, rounding in PUPLSCAL times NAXIS1


def _stpsf_disk_diameter(npup):
    """POPPY spans the disk between the first and last sample centers."""
    return (npup - 1) / npup


def _stpsf_opd_m_to_nm(opd_m):
    """Convert STPSF-sign OPD in meters to accumulated optical path in nanometers."""
    return jnp.asarray(-m2nm * opd_m)


def _pupil_array(hdu):
    """Return the array of a file on the square around the primary mirror."""
    data = np.asarray(hdu.data, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != data.shape[1] or not np.isfinite(data).all():
        raise ValueError("expected a finite square pupil array")
    if not np.isclose(
        hdu.header["PUPLSCAL"] * len(data), _MAP_WIDTH_M, rtol=_PUPIL_SCALE_RTOL, atol=0
    ):
        raise ValueError("expected the JWST pupil scale")
    return data


def read_pupil(hdu) -> np.ndarray:
    """Return the transmission of the telescope, with +x along V2 and +y along V3.

    Args:
        hdu: The primary HDU of a pupil that STPSF ships, such as
            ``jwst_pupil_RevW_npix1024``. A cell holds its open share, or in some files
            the number of its open parts, ``OVERSAMP`` squared of them.

    Returns:
        The open share of every cell.

    Raises:
        ValueError: The file is not a pupil of JWST, or has values that are no shares.
    """
    data = _pupil_array(hdu)
    if hdu.header["CONTENTS"] != "JWST Pupil":
        raise ValueError(f"expected a pupil of JWST, not {hdu.header['CONTENTS']!r}")
    if data.max() > 1:
        data = data / hdu.header["OVERSAMP"] ** 2
    if data.min() < 0 or not 0 < data.max() <= 1:
        raise ValueError("the pupil has values that are no shares of a cell")
    return data


def read_ote_opd_nm(hdu, *, field_table, v2v3_arcsec) -> np.ndarray:
    """Read the path of the telescope from a file of STPSF, for one field point.

    Such a file is without the field of any camera, unlike the measurement of a date,
    which :func:`read_wss_wavefront` reads.

    Args:
        hdu: The primary HDU, for example of
            ``JWST_OTE_OPD_cycle1_example_2022-07-30.fits``, with its ``BUNIT``.
        field_table: The HDU list of the camera, such as
            ``field_dep_table_niriss.fits``.
        v2v3_arcsec: Field point of the observation: V2Ref and V3Ref of its aperture
            in the SIAF.

    Returns:
        Accumulated path in nm, with +x along V2 and +y along V3.
    """
    path = _pupil_array(hdu) * _METERS_PER[hdu.header["BUNIT"]]
    # The unit disk of the file ends in the middle of its outermost cells.
    axis = np.linspace(-_MAP_WIDTH_M / 2, _MAP_WIDTH_M / 2, len(path))
    path += _field_term_m(
        field_table, v2v3_arcsec, *np.meshgrid(axis, axis), refocus=True
    )
    return np.asarray(_stpsf_opd_m_to_nm(path))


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
            holds. Each segment goes on past its edges, so the map can be turned or
            sampled again. Only the amplitude of the pupil says where the mirror is.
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
    sensing_field_table: Any = None,
) -> WssWavefront:
    """Read a measured wavefront and move it to the field point of an observation.

    The path of the mirror steps from one segment to the next. Every sample is
    interpolated within the segment that it lies on, so the steps stay sharp.

    Args:
        wss: The HDU list of a wavefront file of MAST
            (``R<date>-NRCA3_FP1-<n>.fits``), for the date of the observation. Its
            ``PUPIL_MASK`` says which segment a cell belongs to.
        camera_at_sensing: The HDU list of the camera's own error at the sensing
            point, the target phase map that STPSF ships, in the unit of its
            ``BUNIT``. There is one for each sensing point, and it has to name its own
            in ``APERNAME``.
        field_table: STPSF field dependence table of the science instrument
            (NIRCam, NIRISS or NIRSpec). A single unlabeled table means NIRCam.
        v2v3_arcsec: Field point of the observation: V2Ref and V3Ref of its aperture
            in the SIAF.
        n_pupil: Side of the pupil grid of the camera's inputs.
        pixel_m: Pixel of that grid. The grid is centered on the pupil.
        sensing_field_table: The table of NIRCam, if ``field_table`` is that of another
            camera, because NIRCam senses the wavefront. Each camera is then taken as
            set at the mean focus of its own field. That holds to the accuracy of the
            setting, so leave the focus free in a fit.

    Returns:
        The wavefront. Read its four fields by name, including ``reader``.

    Raises:
        ValueError: The sensing point of the file is not one of the two that are
            known, the labels of the segments lie elsewhere than on the mirror, as in a
            file that was mirrored, there is path outside of them, the camera's map is
            that of another point or does not name its point or a known unit, or the
            field table has a basis that is not read here.
    """
    parts = wss_components(
        wss,
        camera_at_sensing=camera_at_sensing,
        field_table=field_table,
        v2v3_arcsec=v2v3_arcsec,
        n_pupil=n_pupil,
        pixel_m=pixel_m,
        sensing_field_table=sensing_field_table,
        continuation=None,
    )
    primary = wss[0].header
    return WssWavefront(
        parts.opd_nm, str(primary["DATE-OBS"]), primary["APERNAME"], _WSS_READER
    )


class WssComponents(NamedTuple):
    """Sampled paths in meters, positive for advance.

    Arrays are (y, x) along (V3, V2). The field term is science minus sensing.
    Combine before conversion to preserve precision. Both output paths are in
    late-positive nm, zero outside the chosen continuation's support.
    """

    measured_m: np.ndarray
    camera_m: np.ndarray
    field_m: np.ndarray
    support: np.ndarray

    @property
    def opd_nm(self) -> np.ndarray:
        """Telescope alone, with the sensing camera subtracted."""
        path = self.measured_m - self.camera_m + self.field_m
        return np.asarray(_stpsf_opd_m_to_nm(np.where(self.support, path, 0.0)))

    @property
    def with_camera_nm(self) -> np.ndarray:
        """Path retaining the sensing camera's contribution."""
        path = self.measured_m + self.field_m
        return np.asarray(_stpsf_opd_m_to_nm(np.where(self.support, path, 0.0)))


def wss_components(
    wss: Any,
    *,
    camera_at_sensing: Any,
    field_table: Any,
    v2v3_arcsec: tuple[float, float],
    n_pupil: int,
    pixel_m: float,
    continuation: Callable[[np.ndarray], np.ndarray] | None,
    sensing_field_table: Any = None,
) -> WssComponents:
    """Sample the paths of :func:`read_wss_wavefront` before combining them.

    Supply the same HDUs and science (V2, V3) in arcsec. The centered square
    needs a positive sample count n_pupil and positive finite pitch pixel_m
    in meters. Columns increase
    along V2, rows along V3. The same aperture, unit, label and basis checks
    apply. Choose continuation explicitly.

    None extends each segment separately over its nearest region, with
    support everywhere as in the standard reader. A callable instead takes
    RESULT_PHASE in microns and must return a finite filled array in microns
    on that grid. In this convention zeros mark gaps. Support is where cubic
    interpolation of the original nonzero indicator is positive. Use this
    only for reductions in which a true zero is indistinguishable from a gap.
    """
    if n_pupil < 1 or not 0 < pixel_m < np.inf:
        raise ValueError(
            "expected a positive pupil size and finite positive pitch in m"
        )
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
    between = sensing_field_table is not None
    sensing = sensing_field_table if between else field_table
    default = "" if between else "nircam"
    if sensing[0].header.get("INSTR", default).lower() != "nircam":
        raise ValueError("NIRCam senses the wavefront. Supply its sensing_field_table.")
    unit = camera_at_sensing[0].header.get("BUNIT")
    if unit not in _METERS_PER:
        raise ValueError(f"the map of the camera's error has the unit {unit!r}")
    x = (np.arange(n_pupil) - (n_pupil - 1) / 2) * pixel_m
    xx, yy = np.meshgrid(x, x)
    result = np.asarray(wss["RESULT_PHASE"].data)
    labels = np.asarray(wss["PUPIL_MASK"].data)
    camera = np.asarray(camera_at_sensing[0].data)
    middle = _measured_middle(len(result))
    _require_place(result, labels, middle)
    if continuation is None:
        measured = np.zeros_like(xx)
        support = np.ones_like(xx, dtype=bool)
        segment = _nearest_segment(xx, yy)
        for label in range(1, len(_CENTERS) + 1):
            here = segment == label
            surface = _continued(result, labels == label)
            measured[here] = _sample(surface, x, middle, here) * um2m
    else:
        support = _sample(np.float64(result != 0), x, middle) > 0
        filled = np.asarray(continuation(result.copy()))
        if filled.shape != result.shape or not np.isfinite(filled).all():
            raise ValueError("expected finite continued phase on the RESULT_PHASE grid")
        measured = _sample(filled, x, middle) * um2m
    camera = (
        _sample(camera, x, _camera_middle(len(camera), aperture)) * _METERS_PER[unit]
    )
    field = _field_term_m(
        field_table, v2v3_arcsec, xx, yy, refocus=between
    ) - _field_term_m(sensing, _SENSING_V2V3[aperture], xx, yy, refocus=between)
    return WssComponents(measured, camera, field, support)


def _nearest_segment(x_m, y_m):
    """Return the label of the segment whose center is nearest, 1 to 18."""
    handicap = 2 * _SPACING_M * _CORNER_GAP_M * _IS_CORNER
    away = [
        (x_m - v2) ** 2 + (y_m - v3) ** 2 + more
        for (v2, v3), more in zip(_CENTERS, handicap, strict=True)
    ]
    return np.argmin(away, axis=0) + 1


def _require_place(result, labels, middle):
    """Refuse a map whose segments do not lie where those of the mirror do."""
    rows, columns = np.nonzero(labels)
    cell = _MAP_WIDTH_M / len(labels)

    def agreement(up, right):
        near = _nearest_segment(
            (columns - middle - right) * cell, (rows - middle - up) * cell
        )
        return np.mean(near == labels[rows, columns])

    moves = [(0, 0), *((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)]
    shares = [agreement(*move) for move in moves] if rows.size else [0.0]
    if not shares[0] > _LABELS_AGREE or np.argmax(shares):
        raise ValueError(
            f"{shares[0]:.0%} of the labels in PUPIL_MASK belong to the segment there, "
            f"and most of them with the map moved by {moves[np.argmax(shares)]} cells: "
            "this file was mirrored, cut or sampled again"
        )
    if np.any(np.asarray(result)[labels == 0]):
        raise ValueError(
            "RESULT_PHASE has path outside the segments of PUPIL_MASK, so one of the "
            "two was mirrored or moved"
        )


def _sample(array, x_m, middle, where=...):
    """Cubic interpolation of a map at ``x_m`` from its middle on both axes."""
    at = x_m / (_MAP_WIDTH_M / array.shape[0]) + middle
    rows, columns = np.meshgrid(at, at, indexing="ij")
    return np.asarray(
        map_coordinates(
            np.float64(array), (rows[where], columns[where]), order=3, mode="nearest"
        ),
        dtype=np.float64,
    )


def _continued(opd, own, passes=3):
    """Carry the surface of one segment past its cells.

    That is the plane through them, and in the next cells also the mean of what the
    neighbors have above it.
    """
    rows, columns = np.indices(own.shape)
    terms = np.stack([np.ones(own.shape), rows, columns], axis=-1)
    surface = terms @ np.linalg.lstsq(terms[own], np.float64(opd[own]), rcond=None)[0]
    lit = np.nonzero(own)
    box = tuple(slice(max(i.min() - passes, 0), i.max() + passes + 1) for i in lit)
    known = own[box]
    rest = np.where(known, opd[box] - surface[box], 0.0)
    for _ in range(passes):
        padded, weight = (np.pad(a, 1) for a in (rest, known * 1))
        total, count = (
            sum(np.roll(a, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1))[
                1:-1, 1:-1
            ]
            for a in (padded, weight)
        )
        new = ~known & (count > 0)
        rest = np.where(new, total / np.maximum(count, 1), rest)
        known = known | new
    surface[box] += rest
    return surface


def _field_term_m(table, v2v3_arcsec, xx_m, yy_m, *, refocus=False):
    """The telescope's own wavefront at a field point, in m, without piston and tilt.

    With ``refocus`` the mean focus over the field of its camera is taken off.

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
        if z == 3 and refocus:
            focus = _FOCUS_NM[header["INSTR"].lower()] * nm2m
            coefficient -= focus / _METERS_PER[header["OPDUNIT"]]
        total += coefficient * noll_zernike(z + 1, rho, theta)
    return np.where(rho <= 1, total, 0.0) * _METERS_PER[header["OPDUNIT"]]


def dither_offset(header: Mapping[str, Any]) -> tuple[float, float]:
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


def open_slope_file(path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read the arrays and the header values of a slope image.

    Args:
        path: A ``rate``, ``rateints`` or ``calints`` file.

    Returns:
        The planes and the header. The keywords of the SCI extension are added to those
        of the primary header. ``var_flat`` is among the planes if the file has it.
        For NIRISS, nonpositive or nonfinite photon variances become infinity
        and the affected pixels acquire DO_NOT_USE. The slopes are preserved.
    """
    from astropy.io import fits

    with fits.open(path) as file:
        header = {**file[0].header, **file["SCI"].header}
        planes = {
            name.lower(): np.array(file[name].data)
            for name in ("SCI", "DQ", "VAR_POISSON", "VAR_RNOISE", "VAR_FLAT")
            if name != "VAR_FLAT" or name in file
        }
    if header.get("INSTRUME") == "NIRISS" or header.get("DETECTOR") == "NIS":
        # A negative median rate is recorded with exactly zero photon variance.
        photons = planes["var_poisson"]
        invalid = ~np.isfinite(photons) | (photons <= 0)
        planes["dq"][invalid] |= 1  # DO_NOT_USE
        planes["var_poisson"] = np.where(invalid, np.inf, photons)
    return planes, header


def pixel_basis(header: Mapping[str, Any]):
    """Read the sides and the angle of a pixel from the world coordinates of a file.

    The matrix of the file (``CDi_j``, or ``PCi_j`` with ``CDELTi``, in degrees) turns
    pixels into east and north. Its rotation belongs to the pointing. What remains are
    the lengths of the two pixel axes and the angle between them.

    Args:
        header: Values by FITS keyword, with those of the SCI header.

    Returns:
        ``((a, b), (c, d))`` in arcsec, with the second pixel axis on +y. None if the
        header has no matrix, or if its axes are at a right angle: the pipeline writes
        such a one from the two scales of the aperture, without the angle between
        them, until it fits the distortion. Take the
        published pixel then.

    Raises:
        ValueError: If the matrix is singular or not finite.
    """
    matrix = _sky_matrix(header)
    if matrix is None:
        return None
    width, height, cosine = _sides(matrix)
    if abs(cosine) < _NO_SHEAR:
        return None
    return (
        (float(width * np.sqrt(1 - cosine**2)), 0.0),
        (float(width * cosine), float(height)),
    )


def _sky_matrix(header):
    """Return the arcsec to east and north per column and row of a file, or None."""
    places = [f"{i}_{j}" for i in (1, 2) for j in (1, 2)]
    if any(f"CD{at}" in header for at in places):
        matrix = np.reshape([header.get(f"CD{at}", 0.0) for at in places], (2, 2))
    elif "CDELT1" in header:
        steps = np.array([header["CDELT1"], header["CDELT2"]], dtype=np.float64)
        one = dict(zip(places, (1.0, 0.0, 0.0, 1.0), strict=True))
        matrix = np.reshape([header.get(f"PC{at}", one[at]) for at in places], (2, 2))
        if np.allclose(matrix @ matrix.T, np.eye(2), rtol=0, atol=_NO_SHEAR):
            # Before the distortion is fitted, the pipeline writes the rotation and
            # the scales of the two pixel axes. The standard would scale the axes of
            # the sky by them, which at most rolls gives a pixel of another shape.
            matrix = np.sign(steps)[:, None] * matrix * abs(steps)
        else:
            matrix = matrix * steps[:, None]
    else:
        return None
    if not 0 < abs(np.linalg.det(matrix)) < np.inf:
        raise ValueError(f"the matrix of the file, {matrix.tolist()}, is singular")
    return deg2arcsec * matrix


def _sides(matrix):
    """Return the two sides of a pixel and the cosine of the angle between them."""
    columns = np.asarray(matrix, dtype=np.float64).T
    width, height = np.linalg.norm(columns, axis=1)
    return width, height, columns[0] @ columns[1] / (width * height)


def roll_deg(header):
    """Return the angle of the rows of a file, east of north."""
    return float(header["ROLL_REF"]) + float(header["V3I_YANG"])
