"""NIRCam as a live optic: the relay of one channel, for images or for coronagraphy.

:func:`nircam_optics` puts the prescription of ``NIRCamInputs`` into a
``physicaloptix.live.LiveOptics``. The response and the zero point belong to the gain of
the instrument, the handedness of the sky to the pointing, and the pixels to the
detector.

**What moves an image.** On the axes (x, y) of the detector:

- A pointing, ``offset_arcsec``, moves the star on the mask and in the image, so its
  leak changes. A tilt of the wavefront in front of the mask does the same.
- A shift of the detector, ``Pose``, moves the finished image, and the star stays where
  it is on the mask. A tilt of the wavefront behind the mask does the same.

Both move the image toward +x when they are positive in x, and so does a path that rises
toward +x of the detector.

**Frames.** The second pixel axis sets the instrument's +y. For NIRCam the sky
position angle of that axis is ROLL_REF + V3I_YANG, with east to the left. Thus a
positive V3I_YANG puts V3 clockwise from +y. The relay reflects y once, so the
entrance pupil and paths (+x along V2, +y along V3) turn counterclockwise by
that angle before reflection. The mask, stop, support, and instrument path stay
on the instrument axes. A live optic takes the named telescope modes as the
detector sees them, so they include the reflection too.
"""

import math
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from hwoutils.constants import nm2um
from hwoutils.leaves import as_float_leaf
from jaxtyping import ArrayLike
from optixstuff import Outline
from optixstuff.grids import Frame
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import PlaneKind
from physicaloptix.elements import (
    AngularMask,
    SampledOptic,
    SampledPhaseScreen,
    TabulatedPhaseScreen,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import Stage
from physicaloptix.transforms import FullBandFraunhofer

from instrumentarium.jwst_files import _MAP_WIDTH_M
from instrumentarium.jwst_optics import (
    mirror_outline,
    placed,
    relay,
    sampled_outline,
    telescope,
)
from instrumentarium.nircam import _WAVELENGTH_MATCH_RTOL, NIRCamInputs

__all__ = ["lyot_outline", "mirror_outline", "nircam_optics"]

# Name of the frame of the stop, the exit pupil behind the mask.
LYOT_FRAME = "lyot_exit"

# Tilt by the wedge of the coronagraph's stops, for the short and the long channel: the
# range in nm that the source gives for the curve, and the coefficients of Noll mode 3
# in nm against micrometers, highest power first. From ctilt_short and ctilt_long of
# NIRCamFieldAndWavelengthDependentAberration in
# https://github.com/spacetelescope/stpsf/blob/develop/stpsf/optics.py
_WEDGE_CURVES_NM = (
    ((1700.0, 2300.0), (-1620.3792, 3240.7584)),
    # Fitted up to 4500 nm. STPSF uses it for F460M and F480M too, and so does this.
    ((2500.0, 5000.0), (-134.9596, 1939.0256, -8683.2786, 12515.1242)),
)


def nircam_optics(
    inputs: NIRCamInputs,
    band: Band,
    basis_arcsec: Sequence[Sequence[float]],
    *,
    si_map: tuple[ArrayLike, ArrayLike] | None = None,
    si_tilt_reference_nm: float | None,
    response: Transmission | None = None,
    n_ote_modes: int = 11,
    n_si_modes: int = 11,
    si_prefix: str = "si",
    mask_oversample: int = 4,
    point_star_arcsec: float | None = 1e-3,
    mirror: Outline | None = None,
    stop: Outline | None = None,
) -> LiveOptics:
    """Build the optic of one NIRCam channel over one band.

    The stages of its path. A stage is there if ``inputs`` has its array, and
    ``lyot_stop`` also with ``stop``, ``si_opd`` also with ``si_map``. ``inversion`` is
    always there, and ``si_modes`` unless ``n_si_modes`` is 3 or less:

    ==============  ==========================================================
    ``ote_opd``     the telescope's calibrated path
    ``inversion``   the reflection in y
    ``focal_mask``  the mask, sampled again at every wavelength
    ``lyot_stop``   the stop as an outline; its ``placement`` shifts, turns,
                    stretches and shears it, and its ``edge_offset_m`` moves its edge
    ``si_support``  the support of the instrument's surface
    ``si_opd``      the instrument's measured path
    ``si_modes``    changes of it, as named modes ``si_z4``, ``si_z5``, ...
                    or with another ``si_prefix``
    ==============  ==========================================================

    The telescope modes ``ote_z4``, ``ote_z5``, ... are ``optic.modes``. All modes start
    at zero. They are Noll modes of 1 nm rms on the full disk, without the piston, tip
    and tilt that they have on the open part of the pupil. Those belong to the pointing
    and to the pose.

    **Edges that a fit can move.** With ``mirror`` the entrance is drawn from an
    outline, each sample with its open share, so a gap of 7 mm darkens a sample of 26 mm
    by what it covers. ``optic.entrance.edge_offset_m`` holds the offsets of its edges,
    in meters and positive toward the dark: one number for each name in the outline,
    ``["gap"]``, ``["strut"]`` and ``["rim"]`` in that of :func:`mirror_outline`. The
    offset of the stop is ``optic.path.stage("lyot_stop").edge_offset_m``. All start at
    zero.

    To replace a map in V2/V3, change ``inputs.ote_opd_nm`` before building the
    optic. The map in the ``ote_opd`` stage has already been turned. The light
    that the stop passes without the mask, which a zero point needs, is
    ``optic.passed_share(optic.path.stage("lyot_stop").placement)``.

    Args:
        inputs: The prescription, including ``v3_idl_y_angle_deg`` from the exposure
            or the aperture. Its ``si_opd_nm`` is taken as the same path at every
            wavelength, unless ``si_map`` is given. The band has to hold the one
            wavelength that it was measured at.
        band: Wavelengths that the optic accepts.
        basis_arcsec: The detector's pixel basis ``((a, b), (c, d))`` in arcsec, which
            maps steps in (column, row) to (x, y). Only the angle of its second column
            from +y sets the instrument axes. The telescope pattern turns clockwise
            from them by the SIAF ``V3IdlYAngle``. The basis has positive determinant.
            The pointing sets the parity on the sky.
        si_map: Path of the instrument as ``(wavelengths_nm, maps_nm)``, linear in
            wavelength between the measured ones. They have to span the band. The maps
            are in nm and positive where the light is late, so a path of STPSF, in
            meters and of the other sign, is multiplied by -1e9 first. This holds for
            the maps of ``inputs`` too, and ``NIRCamInputs.from_bundle`` does it.
        si_tilt_reference_nm: Wavelength at which the wedge of the coronagraph leaves no
            tilt in the instrument's path as it is given: in the maps of STPSF 3350 nm
            in the long channel, and 2100 nm in the short one. It has no default,
            because maps that still hold the tilt and maps without it look alike. The
            tilt at the mean wavelength of ``response`` is what the observatory takes
            out by pointing, so the maps are referred to that one.
            None for maps that already are, or for a path without the wedge. The wedge
            is in the stop, so an optic without a stop has none, and this is not used.
        response: Relative number of electrons per photon over the whole band, for that
            mean.
        n_ote_modes: Highest Noll mode of the telescope. Three or less gives none.
        n_si_modes: The same for the instrument.
        si_prefix: Start of the names of the instrument's modes. The two channels see
            one telescope and have surfaces of their own, so a fit of both needs two
            prefixes, for example ``"sw"`` and ``"lw"``.
        mask_oversample: Samples of the mask per lambda/D. The error is 4e-6 of the peak
            of the image, with 2 as well as with 4, for a star on the axis and squares
            and edges far from it, at 256 pupil samples. It grows toward an edge,
            because a sample is on one side of it or the other. For a source on an edge
            of a small square, at 32 pupil samples, 4 samples differ from 32 by 12 to 27
            percent of its peak and by up to a quarter of its light at one wavelength.
            Two lambda/D from the edge it is 1 percent. More samples help slowly: with
            16 a source on the edge still differs by 3 to 6 percent.
        point_star_arcsec: Largest star that is drawn as one point, by its diameter in
            arcsec, and not as a disk of seven. A larger one is refused: give a larger
            number, or None for the disk of every star, also for one whose diameter is a
            free value. Behind MASK335R in F444W, 30 mas from the middle of the mask,
            the point of a star of 1 mas is off by 9e-6 of its brightest pixel, or 2e-8
            of its peak without the mask. That is 0.002 of the photon noise of that
            pixel in a frame of a star of 2.8 Jy. It grows as the square of the
            diameter: 9e-8 at 0.1 mas, 2.3e-6 at 0.5 mas and 2.3e-4 at 5 mas.
        mirror: Outline of the mirror in meters, in place of ``inputs.pupil_amplitude``,
            on the same axes. :func:`mirror_outline` takes it from a raster, which may
            be finer than the grid of ``inputs``. A sample that a gap cuts then counts
            for its open share. In ``inputs`` it is an amplitude and counts for its
            square, so that all images are about 1 percent brighter.
        stop: Outline of the stop in meters, in place of the one that
            :func:`lyot_outline` takes from ``inputs.lyot_amplitude``. Give that of the
            finest raster: from 256 samples a curved edge is less well known.

    Returns:
        The optic. ``dataclasses.replace(optic, modes=...)`` takes other telescope
        modes, as the detector sees them.

    Raises:
        ValueError: If the aperture angle is missing, if the basis mirrors the
            detector, if the instrument's path is not
            measured over the whole band, if the response is missing or does not cover
            it, or if the curve of the wedge does not reach its mean.
    """
    angle = inputs.v3_idl_y_angle_deg
    if angle is None:
        raise ValueError(
            "give NIRCamInputs.v3_idl_y_angle_deg from the aperture or pass the "
            "exposure header with V3I_YANG to NIRCamInputs.from_bundle"
        )
    diameter_m = inputs.pupil_diameter_m
    front = telescope(
        inputs.pupil_amplitude,
        diameter_m,
        inputs.ote_opd_nm,
        angle,
        basis_arcsec,
        mirror,
    )
    pupil, stages = front.entrance.grid, []
    if inputs.focal_mask is not None:
        frame = Frame(band.low_nm, diameter_m, "circumscribed")
        window = FullBandFraunhofer(pupil, frame, mask_oversample)
        stages.append(Stage("focal_mask", AngularMask(inputs.focal_mask, window)))
    # The light on the instrument's modes: what the stop passes, or else the pupil.
    passed = np.asarray(front.amplitude)[::-1]
    if stop is not None:
        stages.append(Stage("lyot_stop", placed(stop, pupil, diameter_m)))
        passed = np.asarray(stop.shares(pupil, pupil_diameter_m=diameter_m))
    elif inputs.lyot_amplitude is not None:
        passed = np.asarray(inputs.lyot_amplitude)
        stop = lyot_outline(passed, diameter_m)
        stages.append(Stage("lyot_stop", placed(stop, pupil, diameter_m)))
    if inputs.si_support is not None:
        passed = passed * np.asarray(inputs.si_support)
        support = as_float_leaf(inputs.si_support)
        stages.append(
            Stage("si_support", SampledOptic(support, pupil, PlaneKind.PUPIL))
        )
    reference_nm = None if stop is None else si_tilt_reference_nm
    surface = _si_surface(inputs, band, pupil, si_map, reference_nm, response)
    if surface is not None:
        stages.append(Stage("si_opd", surface))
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


def _si_surface(inputs, band, pupil, si_map, reference_nm, response):
    """Return the stage of the instrument's path, referred to the tilt of the band."""
    if si_map is None and inputs.si_opd_nm is None:
        return None
    at_nm = inputs.si_wavelength_nm
    if si_map is None and not math.isclose(
        at_nm,
        min(max(at_nm, band.low_nm), band.high_nm),
        rel_tol=_WAVELENGTH_MATCH_RTOL,
        abs_tol=0,
    ):
        raise ValueError(
            f"the instrument's path was measured at {at_nm} nm, outside {band}; give "
            "si_map with maps that span the band"
        )
    tilt = 0.0
    if reference_nm is not None:
        if response is None:
            raise ValueError(
                "the tilt of the wedge needs the response, for the mean wavelength of "
                "the band; give si_tilt_reference_nm=None for a path without it"
            )
        tilt = _si_wedge_correction_nm(
            pupil, inputs.pupil_diameter_m, reference_nm, band, response
        )
    if si_map is None:
        return SampledPhaseScreen(inputs.si_opd_nm + tilt, pupil)
    wavelengths, maps = np.asarray(si_map[0]), jnp.asarray(si_map[1])
    if not wavelengths[0] <= band.low_nm <= band.high_nm <= wavelengths[-1]:
        raise ValueError(
            f"the instrument's path is measured from {wavelengths[0]} to "
            f"{wavelengths[-1]} nm and is not extended to {band}"
        )
    return TabulatedPhaseScreen(maps + tilt, wavelengths, pupil)


def lyot_outline(lyot_amplitude, pupil_diameter_m, *, straight_px=0.0) -> Outline:
    """The stop outline of a Lyot raster: its level-one-half contour, in meters.

    This is a declared reconstruction. The raster is the only public description of the
    stop, so the outline is its half-transmission contour as
    ``optixstuff.Outline.from_sampled`` draws it. A graded raster (area coverage) gives
    the edge to a small fraction of a sample, and a binary raster gives its staircase to
    half a sample.

    Args:
        lyot_amplitude: Host-readable array ``(n, n)`` of the stop transmission on the
            pupil grid of ``NIRCamInputs``, in the exit frame.
        pupil_diameter_m: Pupil diameter in meters, the extent of the raster.
        straight_px: Join points of the contour into straight edges while they lie
            within this many samples of them.

    Returns:
        The ``optixstuff.Outline`` in meters, in the ``"lyot_exit"`` frame.

    Raises:
        ValueError: The raster is not square or holds no contour.
    """
    return sampled_outline(lyot_amplitude, pupil_diameter_m, LYOT_FRAME, straight_px)


def _si_wedge_correction_nm(pupil, diameter_m, reference_nm, band, response):
    """Path in nm that moves the tilt of a coronagraph's wedge to the mean of a band.

    Args:
        pupil: Grid of the pupil.
        diameter_m: Width of that grid in meters.
        reference_nm: Wavelength at which the maps have no tilt from the wedge.
        band: The band, which the response has to cover.
        response: Relative electrons per photon.
    """
    if not response.low_nm <= band.low_nm <= band.high_nm <= response.high_nm:
        raise ValueError(
            f"the response covers {response.low_nm} to {response.high_nm} nm and not "
            f"all of {band}; give the response of this filter"
        )
    mean_nm = band.center_nm
    if band.width_nm > 0:
        knots_nm = response.wavelength_nm.nm
        inside = (knots_nm > band.low_nm) & (knots_nm < band.high_nm)
        knots_nm = np.r_[band.low_nm, knots_nm[inside], band.high_nm]
        values = np.asarray(response(knots_nm))
        if not np.any(values):
            raise ValueError(
                f"the response is zero over {band}; give the response of this filter"
            )
        mean_nm = float(Transmission(knots_nm, values).mean_nm)
    first, last = sorted((reference_nm, mean_nm))
    curve = [c for (low, high), c in _WEDGE_CURVES_NM if low <= first <= last <= high]
    if not curve:
        raise ValueError(
            f"no curve of the wedge leads from {reference_nm} nm to the mean of the "
            f"band, {mean_nm:.0f} nm. They hold for 1700 to 2300 nm (reference 2100) "
            "and 2500 to 5000 nm (reference 3350). Give si_tilt_reference_nm=None for "
            "maps that are referred to the band"
        )
    ref, mean = np.polyval(curve[0], np.array([reference_nm, mean_nm]) * nm2um)
    # The imported path has the opposite sign to STPSF. Noll mode 3 is 2 y on the unit
    # disk, and a wedge has no edge there. The frame is the detector's, behind the
    # reflection.
    y = np.asarray(pupil.coordinates()[1]) * diameter_m / (_MAP_WIDTH_M / 2)
    return (mean - ref) * 2 * y
