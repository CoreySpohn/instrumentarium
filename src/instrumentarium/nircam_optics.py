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

**Frames.** All maps are sampled on the axes of the detector without their shear, which
is the clock of ``AffineFraunhofer``. The relay reflects y once. The pupil amplitude and
the telescope's path are given in front of that, with +x along V2 and +y along V3. The
stop, the support and the instrument's path are given behind it, as the detector sees
them. A live optic wants the named telescope modes as the detector sees them too, so
they are turned over in y here, once: a path that rises toward +V3 moves the image
toward -y.
"""

from collections.abc import Sequence
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import HostGrid, as_float_leaf
from jaxtyping import Array, ArrayLike
from optixstuff import Placement
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import AbstractChromaticOp, Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    CoordinateInversion,
    GeometricStopRenderer,
    ModeBasis,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
    SampledPhaseScreen,
    tilt_free_basis,
    zernike_basis,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import AffineFraunhofer, FullBandFraunhofer

from instrumentarium.nircam import NIRCamInputs, _stpsf_disk_diameter
from instrumentarium.nircam_observation import _si_wedge_correction_nm, lyot_outline

__all__ = ["TabulatedPhaseScreen", "nircam_optics"]

_TILTS = 3  # Noll modes 1 to 3 are piston, tip and tilt.


class TabulatedPhaseScreen(AbstractChromaticOp):
    """A path measured at some wavelengths, linear in wavelength between them.

    The path is interpolated, and only then divided by the wavelength. A wavelength
    outside the table is refused.

    Attributes:
        opd_nm: Path at each wavelength of the table, shape (K, n, n).
        wavelengths_nm: Increasing wavelengths of the table in nm, K of them.
        grid: Pupil grid of the maps.
    """

    opd_nm: Array = eqx.field(converter=as_float_leaf)
    wavelengths_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    grid: PixelGrid
    plane: ClassVar[PlaneKind] = PlaneKind.PUPIL

    def __check_init__(self):
        """Refuse maps that do not belong to the table or to the grid."""
        table = self.wavelengths_nm.values
        if self.opd_nm.shape != (table.size, *self.grid.shape):
            raise ValueError(
                f"expected maps of shape {(table.size, *self.grid.shape)}, one per "
                f"wavelength, got {self.opd_nm.shape}"
            )
        if not np.all(np.diff(table) > 0):
            raise ValueError("the wavelengths of the table must increase")

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the wavelengths of the table, where the path changes its slope."""
        return self.wavelengths_nm.values

    def at_wavelength(self, wavelength_nm: ArrayLike):
        """Return the screen at one wavelength in nm, which may be traced."""
        opd = interp_linear(
            wavelength_nm, self.wavelengths_nm, self.opd_nm, axis=0, tail="raise"
        )
        return SampledPhaseScreen(opd, self.grid).at_wavelength(wavelength_nm)


def nircam_optics(
    inputs: NIRCamInputs,
    band: Band,
    basis_arcsec: Sequence[Sequence[float]],
    *,
    si_map: tuple[ArrayLike, ArrayLike] | None = None,
    si_tilt_reference_nm: float | None = 3350.0,
    response: Transmission | None = None,
    n_ote_modes: int = 11,
    n_si_modes: int = 11,
    mask_oversample: int = 4,
) -> LiveOptics:
    """Build the optic of one NIRCam channel over one band.

    The stages of its path, each there if ``inputs`` or ``si_map`` has it:

    ==============  ==========================================================
    ``ote_opd``     the telescope's calibrated path
    ``inversion``   the reflection in y
    ``focal_mask``  the mask, sampled again at every wavelength
    ``lyot_stop``   the stop as an outline; ``placement.shift_m`` moves it
    ``si_support``  the support of the instrument's surface
    ``si_opd``      the instrument's measured path
    ``si_modes``    changes of it, as named modes ``si_z4``, ``si_z5``, ...
    ==============  ==========================================================

    The telescope modes ``ote_z4``, ``ote_z5``, ... are ``optic.modes``. All modes start
    at zero. They are Noll modes of 1 nm rms on the full disk, without the piston, tip
    and tilt that they have on the open part of the pupil. Those belong to the pointing
    and to the pose.

    To move a map pixel by pixel, put it into its stage, for example with
    ``eqx.tree_at(lambda o: o.path.stage("ote_opd").opd_nm, optic, opd_nm)``. The light
    that the stop passes without the mask, which a zero point needs, is
    ``physicaloptix.path.reference_node_fractions(optic.path, optic.entrance, nodes_nm,
    through="si_support", without=("focal_mask",))``.

    Args:
        inputs: The prescription. Its ``si_opd_nm`` is taken as the same path at every
            wavelength, unless ``si_map`` is given.
        band: Wavelengths that the optic accepts.
        basis_arcsec: The detector's pixel basis ``((a, b), (c, d))`` in arcsec, which
            maps steps in (column, row) to (x, y). Only its rotation is used.
        si_map: Path of the instrument as ``(wavelengths_nm, maps_nm)``, linear in
            wavelength between the measured ones. They have to span the band.
        si_tilt_reference_nm: Wavelength at which the wedge of the coronagraph leaves no
            tilt in the instrument's path as it is given. Its tilt at the mean
            wavelength of ``response`` is what the observatory takes out by pointing, so
            the maps are referred to that one. None for maps that already are, or for a
            path without the wedge.
        response: Relative number of electrons per photon, for that mean.
        n_ote_modes: Highest Noll mode of the telescope. Three or less gives none.
        n_si_modes: The same for the instrument.
        mask_oversample: Samples of the mask per lambda/D. With 2 or 4 the error is the
            same, 4e-6 of the peak of the star's own image for a mask with squares and
            edges at 256 pupil samples, and 2 is faster.

    Returns:
        The optic. ``dataclasses.replace(optic, modes=...)`` takes other telescope
        modes, as the detector sees them.

    Raises:
        ValueError: If the instrument's path is not measured over the whole band, or
            needs a response that is not given.
    """
    diameter_m, count = inputs.pupil_diameter_m, inputs.pupil_amplitude.shape[0]
    pupil = PixelGrid.pupil(count)
    amplitude = as_float_leaf(inputs.pupil_amplitude)
    pixels = PixelGrid((1, 1), 0, 0, tuple(map(tuple, basis_arcsec)), "arcsec")
    clock_rad = AffineFraunhofer(pupil, pixels, diameter_m).clock_rad

    stages = []
    if inputs.ote_opd_nm is not None:
        stages.append(Stage("ote_opd", SampledPhaseScreen(inputs.ote_opd_nm, pupil)))
    stages.append(Stage("inversion", CoordinateInversion(pupil, axis="y")))
    if inputs.focal_mask is not None:
        frame = Frame(band.low_nm, diameter_m, "circumscribed")
        window = FullBandFraunhofer(pupil, frame, mask_oversample)
        stages.append(Stage("focal_mask", AngularMask(inputs.focal_mask, window)))
    # The light on the instrument's modes: what the stop passes, or else the pupil.
    passed = np.asarray(amplitude)[::-1]
    if inputs.lyot_amplitude is not None:
        passed = np.asarray(inputs.lyot_amplitude)
        stages.append(Stage("lyot_stop", _stop(passed, pupil, diameter_m)))
    if inputs.si_support is not None:
        passed = passed * np.asarray(inputs.si_support)
        support = as_float_leaf(inputs.si_support)
        stages.append(
            Stage("si_support", SampledOptic(support, pupil, PlaneKind.PUPIL))
        )
    surface = _si_surface(inputs, band, pupil, si_map, si_tilt_reference_nm, response)
    if surface is not None:
        stages.append(Stage("si_opd", surface))
    si_modes = _modes("si", n_si_modes, passed, pupil, diameter_m)
    if si_modes is not None:
        screen = PhaseScreen(si_modes, pupil, wavelength_nm=band.center_nm)
        stages.append(Stage("si_modes", screen))

    modes = _modes("ote", n_ote_modes, np.asarray(amplitude), pupil, diameter_m)
    if modes is not None:
        modes = eqx.tree_at(lambda m: m.B, modes, modes.B[:, ::-1])
    entrance = Field(amplitude + 0j, pupil, PlaneKind.PUPIL)
    path = OpticalPath(tuple(stages))
    return LiveOptics(entrance, path, band, diameter_m, modes, clock_rad)


def _stop(raster, pupil, diameter_m) -> PlacedStop:
    """Return the outline of a stop raster, where it was drawn."""
    outline = lyot_outline(raster, diameter_m)
    renderer = GeometricStopRenderer.from_outline(
        outline, pupil, pupil_diameter_m=diameter_m
    )
    return PlacedStop(renderer, outline, Placement(frame=outline.frame), pupil)


def _si_surface(inputs, band, pupil, si_map, reference_nm, response):
    """Return the stage of the instrument's path, referred to the tilt of the band."""
    if si_map is None and inputs.si_opd_nm is None:
        return None
    tilt = 0.0
    if reference_nm is not None:
        if response is None:
            raise ValueError(
                "the tilt of the wedge needs the response, for the mean wavelength of "
                "the band; give si_tilt_reference_nm=None for a path without it"
            )
        table = response.wavelength_nm.nm, np.asarray(response.transmission)
        tilt = _si_wedge_correction_nm(pupil.shape[0], reference_nm, band, *table)
    if si_map is None:
        return SampledPhaseScreen(inputs.si_opd_nm + tilt, pupil)
    wavelengths, maps = np.asarray(si_map[0]), jnp.asarray(si_map[1])
    if not wavelengths[0] <= band.low_nm <= band.high_nm <= wavelengths[-1]:
        raise ValueError(
            f"the instrument's path is measured from {wavelengths[0]} to "
            f"{wavelengths[-1]} nm and is not extended to {band}"
        )
    return TabulatedPhaseScreen(maps + tilt, wavelengths, pupil)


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
