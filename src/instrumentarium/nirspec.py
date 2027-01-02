"""Image slicer of G235H or G395H with two science detectors.

Frames and signs
----------------
Source angles are V2 and V3 in arcsec from the IFU reference at midband.
A positive pointing is subtracted from all sources. The rectified focal
axes are across and along a slice. The telescope builder aligns the pupil.
Columns and rows are zero based. The calibration reverses both NRS2 axes
once. Wavelength increases toward larger science columns on both chips.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import coronachrome as cc
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronachrome import SlicerResponse
from hwoutils.constants import rad2deg
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import refuse_if
from hwoutils.memory import DEFAULT_MAX_BYTES
from hwoutils.numerics import roundoff
from hwoutils.short_read import ShortRead
from hwoutils.transforms import ccw_rotation_matrix
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band
from physicaloptix import LiveOptics, PointSource, SlicerRelay
from physicaloptix.core import Field
from physicaloptix.elements import (
    CoordinateInversion,
    DispersiveScreen,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
    SampledPhaseScreen,
    TabulatedPhaseScreen,
)

from instrumentarium.jwst_optics import relay, telescope
from instrumentarium.nirspec_files import read_nirspec_geometry


class NIRSpec(eqx.Module):
    """G235H or G395H IFU with clear geometric slits.

    The rectangular mirror widths are projected onto the primary. Both
    the mirror and grating widths are assumptions. Both can be fitted.
    """

    camera: cc.SlicerSpectrograph

    @classmethod
    def from_calibration(
        cls,
        files: Mapping[str, Any],
        *,
        grating: str = "G395H",
        band: Band | None = None,
        gwa_tilts: tuple[float, float] | None = None,
        **options,
    ):
        """Build both chips from open models and optional (GWA_XTIL, GWA_YTIL).

        ``band`` is the part of the grating's range to draw, by default all of
        it. The default sampling needs at least 2870 nm, so G235H needs a band.
        Other keywords go to ``from_geometry``.
        """
        geometry = read_nirspec_geometry(
            files, grating=grating, band=band, gwa_tilts=gwa_tilts
        )
        return cls.from_geometry(geometry, **options)

    @classmethod
    def from_geometry(
        cls,
        geometry: cc.TraceGeometry,
        *,
        mirror_width_m=(16.6, 7.9),
        slice_path_nm=None,
        **sampling,
    ):
        """Use a fitted geometry. Override any sampling choice by keyword.

        ``slice_path_nm`` holds the Legendre terms of the path behind each
        slice, as in ``physicaloptix.SlicerRelay``, in the order of the
        reference table. Both gratings take the same array. None is a path of zero.
        """
        zero = np.zeros((30, 2))
        if slice_path_nm is None:
            slice_path_nm = np.zeros((30, 1, 1))
        relay = SlicerRelay(
            mirror_width_m=np.broadcast_to(mirror_width_m, zero.shape),
            mirror_center_m=zero,
            walk_m=zero,
            slice_path_nm=slice_path_nm,
            slice_piston_nm=np.zeros(30),
        )
        settings = dict(
            grid=PixelGrid.regular((226, 226), 0.025, "arcsec"),
            slice_quadrature=(276, 40),
            slit_quadrature=(128, 40),
            grating_shape=(5376, 240),
            pitch_arcsec=(0.02, 0.04),
            deposit=ShortRead(0.29, (112, 40), margin=8),
            read=ShortRead(0.29, (224, 160), points=8, margin=8),
            box=(51, 29),
            samples=5,
        )
        mesh = cc.Sampling(**(settings | sampling))
        return cls(cc.SlicerSpectrograph(geometry, relay, mesh))

    def pupil_angle_deg(self):
        """Rotation from V2,V3 before the telescope's reflection of pupil y."""
        mid = self.camera.geometry.band.center_nm
        jac = jax.jacfwd(self.camera.sky_to_slicer)(jnp.zeros(2), mid)
        (a, b), (c, d) = jac
        det = a * d - b * c
        # Along the slice, the sky direction is (-b, a) / det. Reflecting
        # pupil y makes a negative path gradient along it image toward +y.
        angle = jnp.arctan2(-b / det, a / det) * rad2deg
        return refuse_if(det >= 0, angle, "expected negative IFU parity")

    def telescope(self, pupil, diameter_m, opd_nm=None, *, n_ote_modes=0):
        """Orient a V2,V3 pupil and its path for expose, preserving all four corners.

        Return the rotation in degrees and live optics. The input is a
        square amplitude raster spanning diameter_m, with positive rows
        toward V3. The optical path in nm uses the same axes.
        """
        angle = float(self.pupil_angle_deg())
        n = len(pupil)
        pad = int(np.ceil(n * (np.sqrt(2) - 1) / 2))
        amplitude = np.pad(pupil, pad)
        path = None if opd_nm is None else np.pad(opd_nm, pad)
        ota = telescope(
            amplitude, diameter_m * len(amplitude) / n, path, angle, np.eye(2)
        )
        return angle, relay(
            ota,
            [],
            ota.amplitude,
            self.camera.geometry.band,
            n_ote_modes=n_ote_modes,
            n_si_modes=0,
            si_prefix="ifu",
            point_star_arcsec=0.0,
        )

    def pupil_delay_nm(self, optics, positions_arcsec):
        """Bound the delay of the illuminated pupil over all source directions.

        The support of the pupil at each corner of the field of relative
        angles bounds every interior direction, even for a clipped pupil.
        Include chromatic drift and the range of the derivative of each
        screen's phase in cycles with respect to reciprocal wavelength.
        Refuse a relay whose wavelength dependence cannot be bounded.
        """
        if optics.polarizations is not None or optics.size is not None:
            raise ValueError(
                "pupil delay needs scalar optics without extra magnification"
            )
        entrance = optics.entrance
        if isinstance(entrance, PlacedStop):
            entrance = entrance.lit()
        if not isinstance(entrance, Field):
            raise ValueError("pupil delay needs a Field or PlacedStop entrance")
        radius = self.camera.pupil_extent_arcsec(positions_arcsec)
        if optics.clock_rad:
            radius = abs(ccw_rotation_matrix(optics.clock_rad)) @ radius
        x, y = optics.pupil_axes_m()
        # Maximize over both signs of each angular coordinate. The
        # illuminated pupil can have a hole or be asymmetric.
        support = radius[0] * abs(x) + radius[1] * abs(y[:, None])
        width = 2 * jnp.where(abs(entrance.data) > 0, support, 0.0).max()
        delay = arcsec_to_lambda_d(width, 1.0, 1.0)
        for stage in optics.path.stages:
            op = stage.op
            if isinstance(op, (CoordinateInversion, PlacedStop, SampledOptic)):
                continue
            if isinstance(op, PhaseScreen):
                delay += jnp.ptp(op.opd())
            elif isinstance(op, SampledPhaseScreen):
                delay += jnp.ptp(op.opd_nm)
            elif isinstance(op, TabulatedPhaseScreen):
                # On each interval OPD = a + b * wavelength. Only a adds delay.
                nm = op.wavelengths_nm.values[:, None, None]
                slope = jnp.diff(op.opd_nm, axis=0) / np.diff(nm, axis=0)
                intercept = op.opd_nm[:-1] - nm[:-1] * slope
                delay += jnp.ptp(intercept, axis=(1, 2)).max()
            elif isinstance(op, DispersiveScreen):
                # Phase is linear in wavelength. The largest derivative
                # in reciprocal wavelength is at the red end of each interval.
                nm = op.table_wavelengths_nm
                slope = jnp.diff(op.kernel.imag, axis=1) / jnp.diff(nm)
                cycles = slope.T * op.command / (2 * jnp.pi)
                rate = jnp.tensordot(cycles, op.basis.B, axes=1)
                delay += (nm[1:] ** 2 * jnp.ptp(rate, axis=(1, 2))).max()
            else:
                raise ValueError(f"cannot bound pupil delay of stage {stage.name!r}")
        if optics.modes is not None:
            delay += jnp.ptp(optics.modes.opd())
        return refuse_if(~jnp.isfinite(delay), delay, "nonfinite pupil delay")

    def expose(
        self,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
        response: SlicerResponse | None = None,
        steps: Array | None = None,
    ):
        """Return expected electrons on NRS1 and NRS2 and the shared optical budget.

        Use telescope() for the oriented pupil. Flux times spectral_weights
        includes area, efficiency, duration and bin width once. Supply a
        continuum BandRule or wavelengths in nm with lines=True. With a
        response, steps multiply the stored directions in order.
        """
        fit, counts = self._fit(optics, sources, pointing_arcsec, response)
        frames, budget = fit.image(
            rule, counts, lines=lines, plan=plan, response=response, steps=steps
        )
        return _chips(frames), budget

    def line_moments(
        self,
        optics: tuple[float, LiveOptics],
        position_arcsec,
        nm,
        half_width_px: float,
        *,
        pointing_arcsec=(0.0, 0.0),
    ) -> dict[str, tuple[Array, Array, Array]]:
        """Return light, middle and variance of a point's line in every slice.

        One triple per detector, each value of shape (slices,) in the order of
        the reference table. The middle counts in columns from the middle of
        the slit, as in ``coronachrome.SlicerSpectrograph.line_moments``. A
        slice whose line misses a detector is still listed there.
        """
        _, ota = optics
        shift = jnp.asarray(pointing_arcsec)
        place = jnp.asarray(position_arcsec)
        field, _ = _incident(self.camera, ota, shift, place, nm)
        return _chips(
            [self.camera.on(i).line_moments(field, nm, half_width_px) for i in (0, 1)]
        )

    def _fit(self, optics, sources, pointing_arcsec, response=None):
        angle, ota = optics
        if not sources or any(s.spectral_weights is None for s in sources):
            raise ValueError("supply the expected electrons in every spectral bin")
        positions = jnp.stack([s.position_arcsec for s in sources]) - jnp.asarray(
            pointing_arcsec
        )
        counts = jnp.stack([s.flux * s.spectral_weights for s in sources], axis=1)
        counts = refuse_if(
            abs(self.pupil_angle_deg() - angle) > roundoff(180.0, n_ops=32),
            counts,
            "reorient telescope after sky calibration change",
        )
        # The fit checks all three inputs to the delay before reusing patches.
        delay = (
            self.pupil_delay_nm(ota, positions)
            if response is None
            else response.reference.pupil_delay_nm
        )
        modes = None if ota.modes is None else ota.modes.coeffs
        params = (
            jnp.zeros(2),
            modes,
            self.camera.geometry.wheel_rad,
            self.camera.relay.slice_piston_nm,
        )
        build = eqx.Partial(_build, self.camera, ota)
        return cc.SlicerFit(build, params, positions, delay), counts

    def response(
        self,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
        directions: tuple = (),
        storage: str = "float64",
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> SlicerResponse:
        """Project unit spectra once for repeated calls to expose.

        Each direction is a tuple of increments in pointing (arcsec),
        mode coefficients (nm, None without modes), wheel angles (rad)
        and reflected pistons (nm). max_bytes limits the stored arrays,
        excluding temporary work. Only patches may use float32 storage.
        """
        fit, counts = self._fit(optics, sources, pointing_arcsec)
        options = dict(directions=directions, storage=storage, max_bytes=max_bytes)
        return fit.response(rule, counts, lines=lines, plan=plan, **options)

    def value_and_grad(
        self,
        loss: Callable,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
    ):
        """Evaluate a scalar loss of the chip dictionary and its full gradient.

        Return (loss, images, budget) and slopes in pointing arcsec, mode
        nm, wheel radians, reflected piston nm and incident electrons
        (bins, sources). Use None for the mode slope without modes.
        """
        fit, counts = self._fit(optics, sources, pointing_arcsec)
        (value, frames, budget), (slopes, spectrum) = fit.value_and_grad(
            lambda frames: loss(_chips(frames)), rule, counts, lines=lines, plan=plan
        )
        return (value, _chips(frames), budget), (*slopes, spectrum)


def _chips(frames):
    return dict(zip(("NRS1", "NRS2"), frames, strict=True))


def _build(camera, optics, params):
    shift, modes, wheel, pistons = params
    model = eqx.tree_at(
        lambda m: (m.geometry.wheel_rad, m.relay.slice_piston_nm),
        camera,
        (wheel, pistons),
    )
    if modes is not None:
        optics = eqx.tree_at(lambda o: o.modes.coeffs, optics, modes)
    return model, eqx.Partial(_incident, model, optics, shift)


def _incident(camera, optics, shift_arcsec, position_arcsec, nm):
    xy = camera.sky_to_slicer(position_arcsec - shift_arcsec, nm)
    return optics.slicer_field(xy, nm, camera.cells())
