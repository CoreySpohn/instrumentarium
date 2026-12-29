"""The optics of NIRISS for imaging and aperture masking, behind the telescope of JWST.

The light meets the primary mirror, the reimaged pupil with its wheel, and the surfaces
of the camera. No mask stands in a focal plane, so every path adds to the others. A
positive path in nm means late light, as everywhere in this package.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from hwoutils.constants import arcmin2arcsec, deg2rad
from jaxtyping import ArrayLike
from optixstuff import Arc, Outline, Segment
from optixstuff.spectral import Band, Transmission
from physicaloptix.elements import SampledPhaseScreen
from physicaloptix.elements.modes import noll_zernike
from physicaloptix.live import LiveOptics
from physicaloptix.path import Stage
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import ConvexHull

from instrumentarium.jwst_files import (
    _CENTERS,
    _MAP_WIDTH_M,
    _stpsf_opd_m_to_nm,
    read_pupil,
)
from instrumentarium.jwst_optics import placed, relay, telescope
from instrumentarium.niriss_readout import NIRISSAperture

__all__ = [
    "WHEEL_SHIFT_M",
    "NIRISSInputs",
    "niriss_optics",
    "niriss_response",
    "read_niriss_inputs",
    "si_coefficients_m",
    "wheel_outline",
]

# Name of the frame of the reimaged pupil: +x along V2 and +y against V3.
WHEEL_FRAME = "niriss_exit"
# Where the pupil wheel stands against the mirror, in meters on the primary, from the
# tests on the ground: CV3 and OTIS, as STPSF 2.1.0 gives them.
WHEEL_SHIFT_M = (0.0243 * _MAP_WIDTH_M, -0.0141 * _MAP_WIDTH_M)

# Filters that stand in the pupil wheel. With them that wheel holds no mask, and the
# filter wheel is at CLEAR. The others stand in the filter wheel.
_SHORT = ("F090W", "F115W", "F140M", "F150W", "F158M", "F200W")
_MASKING = ("F277W", "F380M", "F430M", "F480M")
_LONG = {"CLEARP": (*_MASKING, "F356W", "F444W"), "NRM": _MASKING}

# The holes of the NRM (Sivaramakrishnan et al. 2023): hexagons of 0.80 m from flat to
# flat on the middles of the segments B4, C2, B5, B2, C1, B6 and C6, by their labels.
_HOLES = (13, 10, 15, 9, 8, 17, 18)
_HOLE_FLAT_M = 0.80
# The pupil alignment reference of CLEARP, in mm on the wheel, where the mirror is 39 mm
# wide (COM DEV drawing 196847): a disk and three vanes to the rim.
_ON_WHEEL_M = _MAP_WIDTH_M / 39.0
_DISK_RADIUS_M = 6.0 * _ON_WHEEL_M
_VANE_HALF_WIDTH_M = 1.0 * _ON_WHEEL_M
_VANES_DEG = (30.0, 150.0, 270.0)
# The opening around them is 4 percent larger than the mirror, which stays the stop.
_OPENING_RADIUS_M = 1.04 * _MAP_WIDTH_M / 2

_N_CAMERA_MODES = 36  # Noll modes of the camera's path in the CV3 table
_INWARD = 1e-6  # tol: algorithm, step from the edge of the measured field inward


def wheel_outline(pupil: str) -> Outline | None:
    """Return what the pupil wheel leaves open, in meters on the primary mirror.

    Args:
        pupil: PUPIL keyword of the exposure. ``"NRM"`` has seven holes. ``"CLEARP"`` is
            open but for the disk and the three vanes of the alignment reference. A
            filter in this wheel, such as ``"F158M"``, cuts no light of the mirror.

    Returns:
        The outline in the frame ``"niriss_exit"``, centered on the pupil, with +x along
        V2 and +y against V3. None for a filter.

    Raises:
        ValueError: The wheel has no such place, or it holds the grism.
    """
    if pupil in _SHORT:
        return None
    if pupil == "NRM":
        loops = [_hexagon(x, -y) for x, y in _CENTERS[np.array(_HOLES) - 1]]
    elif pupil == "CLEARP":
        loops = [_between_vanes(angle) for angle in _VANES_DEG]
    else:
        raise ValueError(f"{pupil!r} is not NRM, CLEARP or one of {', '.join(_SHORT)}")
    return Outline.from_loops(loops, unit="m", frame=WHEEL_FRAME)


def _hexagon(x_m, y_m):
    """Return the edges of a hole, whose corners point along x like the mirror's."""
    angle = deg2rad * np.arange(0.0, 360.0, 60.0)
    across = _HOLE_FLAT_M / math.sqrt(3)
    corner = np.stack([x_m + across * np.cos(angle), y_m + across * np.sin(angle)], 1)
    return [Segment(a, b) for a, b in zip(corner, np.roll(corner, -1, 0), strict=True)]


def _between_vanes(first_deg):
    """Return the edges of the opening from one vane to the next, 120 degrees on."""

    def beside(vane_deg, side, radius):
        """The point of an edge of a vane at a distance from the middle."""
        turn = side * math.asin(_VANE_HALF_WIDTH_M / radius) + vane_deg * deg2rad
        return (radius * math.cos(turn), radius * math.sin(turn))

    last_deg = first_deg + 120.0
    inner, outer = _DISK_RADIUS_M, _OPENING_RADIUS_M
    corners = [
        beside(first_deg, 1, inner),
        beside(first_deg, 1, outer),
        beside(last_deg, -1, outer),
        beside(last_deg, -1, inner),
    ]
    return [
        Segment(corners[0], corners[1]),
        Arc(corners[1], corners[2], (0.0, 0.0)),
        Segment(corners[2], corners[3]),
        Arc(corners[3], corners[0], (0.0, 0.0), ccw=False),
    ]


def niriss_response(hdu, pupil: str) -> Transmission:
    """Read the relative number of electrons per photon of a filter.

    The table is that of the telescope, the camera and the detector together, without
    the light that the mask in the pupil wheel takes.

    Args:
        hdu: Extension 1 of a file in ``NIRISS/filters`` of the STPSF data.
        pupil: PUPIL keyword of the exposure, which has to go with this filter.

    Returns:
        The response over wavelength.

    Raises:
        ValueError: The table is not of NIRISS, or the two wheels have no such setting.
    """
    from astropy import units as u

    name = hdu.header["FILTER"]
    if hdu.header["INSTRUME"] != "NIRISS":
        raise ValueError(f"expected a table of NIRISS, not {hdu.header['INSTRUME']!r}")
    if name not in _LONG.get(pupil, _SHORT) or (name in _SHORT and name != pupil):
        raise ValueError(f"no exposure has the filter {name} and PUPIL {pupil!r}")
    unit = u.Unit(hdu.columns["WAVELENGTH"].unit)
    nm = (np.asarray(hdu.data["WAVELENGTH"], float) * unit).to_value(u.nm)
    return Transmission(nm, np.asarray(hdu.data["THROUGHPUT"], float))


def si_coefficients_m(table, v2v3_arcsec, *, outside: str = "raise") -> np.ndarray:
    """Return the camera's path at a field point, from the ground test CV3.

    Ten points of the field were measured. Between them the coefficients are
    interpolated with a smooth cubic.

    Args:
        table: The astropy table ``si_zernikes_isim_cv3.fits`` of the STPSF data.
        v2v3_arcsec: Field point, V2Ref and V3Ref of the aperture.
        outside: What to do beyond the measured part of the field: ``"raise"``, or
            ``"edge"`` for the value at the nearest place on its edge.

    Returns:
        The 36 Noll coefficients in meters, in the sign of the table.

    Raises:
        ValueError: The point lies outside, and ``outside`` does not say what to do.
    """
    if outside not in ("raise", "edge"):
        raise ValueError(f"outside is 'raise' or 'edge', not {outside!r}")
    rows = table[table["instrument"] == "NIRISS"]
    points = np.column_stack([rows["V2"], rows["V3"]]) * arcmin2arcsec
    names = [f"Zernike_{i}" for i in range(1, _N_CAMERA_MODES + 1)]
    surface = CloughTocher2DInterpolator(
        points, np.column_stack([rows[k] for k in names])
    )
    where = np.asarray(v2v3_arcsec, dtype=float)
    found = surface(where[None])[0]
    if np.isfinite(found).all():
        return found
    edge = _nearest_on_hull(points, where)
    if outside == "raise":
        raise ValueError(
            f"the field point {tuple(where.tolist())} lies "
            f"{np.hypot(*(where - edge)):.1f} arcsec outside the measured part of the "
            "field. Give outside='edge' for the path on its edge, or one of your own"
        )
    return surface(edge[None] + _INWARD * (points.mean(axis=0) - edge))[0]


def _nearest_on_hull(points, where):
    """Return the place on the edge around some points that is nearest to another."""
    ends = points[ConvexHull(points).simplices]
    along = ends[:, 1] - ends[:, 0]
    share = np.sum((where - ends[:, 0]) * along, axis=1) / np.sum(along**2, axis=1)
    feet = ends[:, 0] + np.clip(share, 0, 1)[:, None] * along
    return feet[np.argmin(np.hypot(*(feet - where).T))]


@dataclass(frozen=True, eq=False)
class NIRISSInputs:
    """What stands in the light, on one grid across the primary mirror.

    Attributes:
        pupil_amplitude: Transmission of the telescope ``(n, n)`` across 6.603464 m,
            with +x along V2 and +y along V3.
        v3_idl_y_angle_deg: ``V3IdlYAngle`` of the aperture.
        wheel: What the pupil wheel leaves open, as :func:`wheel_outline` gives it, or
            None if it cuts no light.
        ote_opd_nm: Path of the telescope at the field point, on the axes of
            ``pupil_amplitude``. None for a telescope without error.
        si_opd_nm: Path of the camera, on the axes of the wheel, at every wavelength the
            same. None for a camera without error.
    """

    pupil_amplitude: ArrayLike
    v3_idl_y_angle_deg: float
    wheel: Outline | None
    ote_opd_nm: ArrayLike | None = None
    si_opd_nm: ArrayLike | None = None

    def __post_init__(self):
        """Refuse maps that are not on the grid of the pupil."""
        shape = np.shape(self.pupil_amplitude)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"the pupil needs a square array, not {shape}")
        for name in ("ote_opd_nm", "si_opd_nm"):
            path = getattr(self, name)
            if path is not None and np.shape(path) != shape:
                raise ValueError(
                    f"{name} has the shape {np.shape(path)}, and the pupil {shape}"
                )


def read_niriss_inputs(
    root,
    pupil: str,
    aperture: NIRISSAperture,
    *,
    ote_opd_nm: ArrayLike | None,
    outside: str = "raise",
    n_pupil: int = 1024,
) -> NIRISSInputs:
    """Read the mirror and the camera from the STPSF data, for one setting.

    Args:
        root: The folder of the STPSF data.
        pupil: PUPIL keyword of the exposure, for :func:`wheel_outline`.
        aperture: Where the star stands: ``NIS_CEN``, ``NIS_AMI1`` or another point of
            the SIAF.
        ote_opd_nm: Path of the telescope at that point: ``opd_nm`` of
            :func:`~instrumentarium.read_wss_wavefront` for a date, or
            :func:`~instrumentarium.jwst_files.read_ote_opd_nm`. None for no error.
        outside: For :func:`si_coefficients_m`. NIS_AMI1 lies 6.5 arcsec outside the
            measured part of the field, so the choice has to be made there.
        n_pupil: Samples across the mirror, as in the name of a pupil file.

    Returns:
        The inputs of :func:`niriss_optics`.
    """
    from astropy.io import fits
    from astropy.table import Table

    root = Path(root)
    wheel = wheel_outline(pupil)
    with fits.open(root / f"jwst_pupil_RevW_npix{n_pupil}.fits.gz") as file:
        mirror = read_pupil(file[0])
    table = Table.read(root / "si_zernikes_isim_cv3.fits")
    modes = si_coefficients_m(table, aperture.v2v3_arcsec, outside=outside)
    return NIRISSInputs(
        mirror,
        aperture.v3_idl_y_angle_deg,
        wheel,
        ote_opd_nm,
        _camera_path_nm(modes, len(mirror)),
    )


def _camera_path_nm(coefficients_m, n):
    """Draw the camera's path, whose unit disk ends in the middle of the outer cells."""
    axis = np.linspace(-1, 1, n)
    x, y = np.meshgrid(axis, axis)
    rho, theta = np.hypot(x, y), np.arctan2(y, x)
    path = np.zeros((n, n))
    for noll, value in enumerate(coefficients_m, 1):
        path += value * noll_zernike(noll, rho, theta)
    return np.asarray(_stpsf_opd_m_to_nm(np.where(rho <= 1, path, 0.0)))


def niriss_optics(
    inputs: NIRISSInputs,
    band: Band,
    basis_arcsec: Sequence[Sequence[float]],
    *,
    wheel_shift_m: Sequence[float] = WHEEL_SHIFT_M,
    n_ote_modes: int = 11,
    n_si_modes: int = 11,
    si_prefix: str = "nis",
    point_star_arcsec: float | None = 1e-3,
    mirror: Outline | None = None,
) -> LiveOptics:
    """Build the optic of NIRISS over one band.

    The stages of its path. A stage is there if ``inputs`` has its array.
    ``inversion`` is always there, and ``si_modes`` unless ``n_si_modes`` is 3 or less:

    ===============  =========================================================
    ``ote_opd``      the telescope's path
    ``inversion``    the reflection in y
    ``pupil_wheel``  the mask in the pupil wheel as an outline; its
                     ``placement`` shifts and turns it, and its
                     ``edge_offset_m`` widens the holes
    ``si_opd``       the camera's path
    ``si_modes``     changes of it, as named modes ``nis_z4``, ``nis_z5``, ...
    ===============  =========================================================

    The telescope modes ``ote_z4``, ``ote_z5``, ... are ``optic.modes``. All modes start
    at zero. They are Noll modes of 1 nm rms on the full disk, without the piston, tip
    and tilt that they have on the light.

    The image is normalized to the light that the mirror collects. The share of it that
    the wheel lets through is
    ``optic.passed_share(optic.path.stage("pupil_wheel").placement)``.

    Args:
        inputs: The prescription.
        band: Wavelengths that the optic accepts.
        basis_arcsec: The detector's pixel basis, as in
            :func:`~instrumentarium.nircam_optics.nircam_optics`.
        wheel_shift_m: Where the wheel starts, in meters on the primary mirror. The
            wheel comes back to its place only to a fraction of a degree, so a fit has
            the placement free for each setting of it.
        n_ote_modes: Highest Noll mode of the telescope. Three or less gives none.
        n_si_modes: The same for the camera.
        si_prefix: Start of the names of the camera's modes.
        point_star_arcsec: Largest star that is drawn as one point, by its diameter in
            arcsec, and not as a disk. A larger one is refused. None for the disk of
            every star.
        mirror: Outline of the mirror in place of ``inputs.pupil_amplitude``, as
            :func:`~instrumentarium.mirror_outline` gives it.

    Returns:
        The optic.

    Raises:
        ValueError: If the basis mirrors the detector.
    """
    front = telescope(
        inputs.pupil_amplitude,
        _MAP_WIDTH_M,
        inputs.ote_opd_nm,
        inputs.v3_idl_y_angle_deg,
        basis_arcsec,
        mirror,
    )
    pupil, stages = front.entrance.grid, []
    passed = np.asarray(front.amplitude)[::-1]
    if inputs.wheel is not None:
        wheel = placed(inputs.wheel, pupil, _MAP_WIDTH_M, shift_m=wheel_shift_m)
        stages.append(Stage("pupil_wheel", wheel))
        passed = passed * np.asarray(
            inputs.wheel.shares(pupil, wheel.placement, pupil_diameter_m=_MAP_WIDTH_M)
        )
    if inputs.si_opd_nm is not None:
        stages.append(Stage("si_opd", SampledPhaseScreen(inputs.si_opd_nm, pupil)))
    return relay(
        front,
        stages,
        passed,
        band,
        n_ote_modes=n_ote_modes,
        n_si_modes=n_si_modes,
        si_prefix=si_prefix,
        point_star_arcsec=point_star_arcsec,
    )
