"""The telescope of JWST in front of a camera, and the modes of both.

The entrance pupil has +x along V2 and +y along V3, seen from the sky. The imagers see
it turned by the ``V3IdlYAngle`` of its aperture and reflected once in y. The IFU uses
the directed along-slice angle instead. Optics at the reimaged pupil and
between the two pupils belong to the camera.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import deg2rad
from hwoutils.leaves import as_float_leaf
from hwoutils.transforms import ccw_rotation_matrix, resample_flux
from jaxtyping import Array, ArrayLike
from optixstuff import Outline, Placement
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    CoordinateInversion,
    ModeBasis,
    PhaseScreen,
    PlacedStop,
    SampledPhaseScreen,
    tilt_free_basis,
    zernike_basis,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage

from instrumentarium.jwst_files import _stpsf_disk_diameter

__all__ = ["mirror_outline"]

# Name of the frame of the telescope's pupil, with +x along V2 and +y along V3.
MIRROR_FRAME = "ote"
_TILTS = 3  # Noll modes 1 to 3 are piston, tip and tilt.
# An edge of the mirror that faces another one is on a gap, or on a strut, if the dark
# between the two is narrower than this. The gaps of JWST are 7 mm wide and its struts
# 0.1 to 0.2 m, and the segment that is missing in the middle is 1.3 m wide.
_WIDEST_GAP_M = 0.03
_WIDEST_STRUT_M = 0.4
_ALONG = 1e-12  # tol: algorithm, of an edge across a ray that runs along it, in m
_AWAY_M = 1e-9  # tol: algorithm, of the next edge from the one that a ray leaves


class Telescope(NamedTuple):
    """The telescope of a camera, as far as the camera's reimaged pupil.

    Attributes:
        entrance: The light on the primary mirror, on the axes of the camera.
        amplitude: Its amplitude or, for an outline, the open share of every sample.
        stages: The path of the telescope and the reflection in y.
        clock_rad: Turn of the axes of the camera on the pixels.
        angle_deg: Turn of the mirror on those axes, counterclockwise.
        diameter_m: Width of the grid on the primary mirror.
    """

    entrance: Field | PlacedStop
    amplitude: Array
    stages: tuple[Stage, ...]
    clock_rad: float
    angle_deg: float
    diameter_m: float


def telescope(
    pupil_amplitude, diameter_m, ote_opd_nm, angle_deg, basis_arcsec, mirror=None
) -> Telescope:
    """Turn the mirror and its path to the axes of a camera, and reflect them.

    Args:
        pupil_amplitude: Transmission of the mirror, with +x along V2 and +y along V3.
        diameter_m: Width of that array.
        ote_opd_nm: The path of the telescope on the same axes, or None.
        angle_deg: Turn before reflection, ``V3IdlYAngle`` for an imager.
        basis_arcsec: The pixel basis. The angle of its second column from +y sets the
            axes of the camera.
        mirror: Outline of the mirror in place of the array, or None.

    Returns:
        The telescope for :func:`relay`.

    Raises:
        ValueError: If the basis mirrors the detector.
    """
    if not np.linalg.det(np.asarray(basis_arcsec, dtype=float)) > 0:
        raise ValueError(
            "the pixel basis needs a positive determinant; a negative one mirrors the "
            "pupil and the mask. If it says that east lies left of north, that "
            "handedness is the parity of the pointing, so leave the mirror out here"
        )
    pupil = PixelGrid.pupil(pupil_amplitude.shape[0])
    if mirror is None:
        amplitude = as_float_leaf(pupil_amplitude)
        if angle_deg:
            # Linear interpolation keeps the pupil weights nonnegative at gaps.
            amplitude = resample_flux(
                amplitude, 1.0, 1.0, pupil.shape, angle_deg, order=1
            )
        entrance = Field(amplitude + 0j, pupil, PlaneKind.PUPIL)
    else:
        entrance = placed(mirror, pupil, diameter_m, clock_rad=angle_deg * deg2rad)
        amplitude = mirror.shares(
            pupil, entrance.placement, pupil_diameter_m=diameter_m
        )
    stages = [Stage("inversion", CoordinateInversion(pupil, axis="y"))]
    if ote_opd_nm is not None:
        if angle_deg:
            ote_opd_nm = resample_flux(
                ote_opd_nm, 1.0, 1.0, pupil.shape, angle_deg, order=3
            )
        stages.insert(0, Stage("ote_opd", SampledPhaseScreen(ote_opd_nm, pupil)))
    clock_rad = _instrument_clock(basis_arcsec)
    return Telescope(
        entrance, amplitude, tuple(stages), clock_rad, angle_deg, diameter_m
    )


def relay(
    telescope: Telescope,
    stages: Sequence[Stage],
    passed: ArrayLike,
    band: Band,
    *,
    n_ote_modes: int,
    n_si_modes: int,
    si_prefix: str,
    point_star_arcsec: float | None,
) -> LiveOptics:
    """Put the stages of a camera behind the telescope, with the named modes of both.

    Args:
        telescope: What :func:`telescope` returned.
        stages: The camera, from the reflected pupil on.
        passed: Transmission of the camera's stops, which weighs its modes.
        band: Wavelengths that the optic accepts.
        n_ote_modes: Highest Noll mode of the telescope. Three or less gives none.
        n_si_modes: The same for the camera, behind all its stages.
        si_prefix: Start of the names of the camera's modes.
        point_star_arcsec: Largest star that is drawn as one point.

    Returns:
        The optic.
    """
    pupil, diameter_m = telescope.entrance.grid, telescope.diameter_m
    stages = [*telescope.stages, *stages]
    si_modes = _modes(si_prefix, n_si_modes, passed, pupil, diameter_m)
    if si_modes is not None:
        screen = PhaseScreen(si_modes, pupil, wavelength_nm=band.center_nm)
        stages.append(Stage("si_modes", screen))

    # Evaluate the polynomials at each sample's original V2/V3 coordinates.
    ote_grid = pupil
    if telescope.angle_deg and n_ote_modes > _TILTS:
        turn = np.asarray(ccw_rotation_matrix(-telescope.angle_deg))
        ote_grid = replace(pupil, basis=turn @ pupil.basis)
    weight = np.asarray(telescope.amplitude)
    modes = _modes("ote", n_ote_modes, weight, ote_grid, diameter_m)
    if modes is not None:
        modes = eqx.tree_at(lambda m: m.B, modes, modes.B[:, ::-1])
    return LiveOptics(
        telescope.entrance,
        OpticalPath(tuple(stages)),
        band,
        diameter_m,
        modes,
        telescope.clock_rad,
        point_star_arcsec=point_star_arcsec,
    )


def placed(
    outline, pupil, diameter_m, *, clock_rad=0.0, shift_m=(0.0, 0.0)
) -> PlacedStop:
    """Place a mirror or stop with an offset for each edge name."""
    offset_m = dict.fromkeys(outline.names, 0.0) or 0.0
    place = Placement(frame=outline.frame, clock_rad=clock_rad, shift_m=shift_m)
    return PlacedStop(outline, place, pupil, offset_m, pupil_diameter_m=diameter_m)


def _modes(name, last, weight, pupil, diameter_m) -> ModeBasis | None:
    """Return named Noll modes that are free of tilt under a pupil weight."""
    if last <= _TILTS:
        return None
    count = pupil.shape[0]
    noll = zernike_basis(pupil, last, diameter=_stpsf_disk_diameter(count)).B[_TILTS:]
    xy_m = diameter_m * np.stack([np.asarray(axis) for axis in pupil.coordinates()])
    free = tilt_free_basis(noll, weight, xy_m)
    names = tuple(f"{name}_z{j}" for j in range(_TILTS + 1, last + 1))
    return ModeBasis(
        free.B, jnp.zeros(len(names)), weight_digest=free.weight_digest, names=names
    )


def _instrument_clock(basis_arcsec):
    """Return the turn of the instrument axes on the detector grid, in radians.

    It is the angle of the second pixel axis from +y, ``atan2(-b, d)`` for the basis
    ``((a, b), (c, d))``. In the SIAF the ideal y axis of an aperture is that axis
    (V3IdlYAngle equals V3SciYAngle), and the pixels are slanted along the first.
    """
    (_, along), (_, up) = basis_arcsec
    return math.atan2(-float(along), float(up))


def sampled_outline(raster, pupil_diameter_m, frame, straight_px) -> Outline:
    """Return the level-one-half contour of a raster, in meters."""
    raster = np.asarray(raster, dtype=np.float64)
    return Outline.from_sampled(
        raster,
        PixelGrid.pupil(len(raster)),
        frame=frame,
        pupil_diameter_m=float(pupil_diameter_m),
        straight_px=straight_px,
    )


def mirror_outline(pupil_amplitude, pupil_diameter_m, *, straight_px=1.0) -> Outline:
    """The outline of a segmented mirror from a raster, with the names of its edges.

    An edge is called ``"gap"`` if less than 30 mm of dark lie between it and the next
    edge, ``"strut"`` if it is less than 0.4 m, and ``"rim"`` otherwise, which holds for
    the hole in the middle too. Each name can have an offset of its own.

    The gaps need a raster in which they are several samples wide. The file
    ``jwst_pupil_RevW_npix4096`` of STPSF has samples of 1.6 mm, and its gaps of 7 mm
    are right to about one of them.

    Args:
        pupil_amplitude: Host-readable array ``(n, n)`` of the transmission of the
            telescope, with +x along V2 and +y along V3.
        pupil_diameter_m: Extent of the raster in meters.
        straight_px: Join points of the contour into straight edges while they lie
            within this many samples of them.

    Returns:
        The ``optixstuff.Outline`` in meters, in the ``"ote"`` frame.

    Raises:
        ValueError: The raster is not square or holds no contour.
    """
    outline = sampled_outline(
        pupil_amplitude, pupil_diameter_m, MIRROR_FRAME, straight_px
    )
    dark_m = _dark_beside_m(outline)
    names = np.where(dark_m < _WIDEST_STRUT_M, "strut", "rim")
    names = np.where(dark_m < _WIDEST_GAP_M, "gap", names)
    return replace(outline, names=tuple(names.tolist()))


def _dark_beside_m(outline):
    """Distance from the middle of every edge, straight into the dark, to the next."""
    start = outline.vertices.values
    loops = np.split(start, np.cumsum(outline.loop_sizes)[:-1])
    way = np.concatenate([np.roll(p, -1, axis=0) - p for p in loops])
    middle = start + way / 2
    out = np.stack((way[:, 1], -way[:, 0]), axis=1) / np.hypot(*way.T)[:, None]
    # Where the ray middle + s out meets the line start + t way of every other edge.
    gap = start[None] - middle[:, None]
    turn = out[:, None, 0] * way[None, :, 1] - out[:, None, 1] * way[None, :, 0]
    turn = np.where(np.abs(turn) < _ALONG, np.nan, turn)
    s = (gap[..., 0] * way[None, :, 1] - gap[..., 1] * way[None, :, 0]) / turn
    t = (gap[..., 0] * out[:, None, 1] - gap[..., 1] * out[:, None, 0]) / turn
    met = (t >= 0) & (t <= 1) & (s > _AWAY_M)
    return np.where(met, s, np.inf).min(axis=1)
