"""G395H image slicer with two science detectors.

Frames and signs
----------------
Source angles are V2 and V3 in arcsec from the IFU reference at midband.
A positive pointing is subtracted from all sources. The rectified focal
axes are across and along a slice. The telescope builder aligns the pupil.
Columns and rows are zero based. The calibration reverses both NRS2 axes
once. Wavelength increases toward larger science columns on both chips.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronachrome import Sampling, SlicerSpectrograph, TraceGeometry
from hwoutils.constants import rad2deg
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import refuse_if
from hwoutils.numerics import roundoff
from hwoutils.short_read import ShortRead
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField
from physicaloptix import PointSource, SlicerRelay
from physicaloptix.live import LiveOptics

from instrumentarium.jwst_optics import relay, telescope
from instrumentarium.nirspec_files import read_nirspec_geometry


class NIRSpec(eqx.Module):
    """G395H IFU with equal initial slice paths and clear geometric slits.

    The rectangular mirror widths are projected onto the primary. Both
    the mirror and grating widths are assumptions. Both can be fitted.
    """

    camera: SlicerSpectrograph

    @classmethod
    def from_calibration(cls, files: Mapping[str, Any], **sampling):
        """Build both chips from the open models listed in nirspec_files."""
        return cls.from_geometry(read_nirspec_geometry(files), **sampling)

    @classmethod
    def from_geometry(
        cls, geometry: TraceGeometry, *, mirror_width_m=(16.6, 7.9), **sampling
    ):
        """Use a fitted geometry. Override any sampling choice by keyword."""
        zero = np.zeros((30, 2))
        relay = SlicerRelay(
            mirror_width_m=np.broadcast_to(mirror_width_m, zero.shape),
            mirror_center_m=zero,
            walk_m=zero,
            slice_ramp_nm=zero[..., None],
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
        return cls(
            SlicerSpectrograph(geometry, relay, Sampling(**(settings | sampling)))
        )

    def pupil_angle_deg(self):
        """Rotation from V2,V3 before the telescope's reflection of pupil y."""
        mid = self.camera.geometry.band.center_nm
        jac = jax.jacfwd(self.camera.sky_to_slicer)(jnp.zeros(2), mid)
        (a, b), (c, d) = jac
        det = a * d - b * c
        # The second column of the inverse is (-b, a) / det.
        angle = jnp.arctan2(b / det, -a / det) * rad2deg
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
        Include chromatic drift and its derivative in reciprocal wavelength.
        """
        c = self.camera
        b = c.geometry.band
        centers, size, _ = c.geometry._layout()

        def source(nm):
            return jax.vmap(lambda xy: c.sky_to_slicer(xy, nm))(positions_arcsec)

        def reach(nm):
            at, speed = jax.jvp(source, (nm,), (jnp.ones_like(nm),))
            return abs(at - nm * speed).max(0)

        radius = (abs(centers) + size / 2).max(0) + jax.vmap(reach)(
            jnp.linspace(b.low_nm, b.high_nm, 65)
        ).max(0)
        x, y = optics.pupil_axes_m()
        # Maximize over both signs of each angular coordinate. The
        # illuminated pupil can have a hole or be asymmetric.
        support = radius[0] * abs(x) + radius[1] * abs(y[:, None])
        width = 2 * jnp.where(abs(optics.entrance.data) > 0, support, 0.0).max()
        delay = arcsec_to_lambda_d(width, 1.0, 1.0)
        for stage in optics.path.stages:
            if hasattr(stage.op, "opd_nm"):
                delay += jnp.ptp(stage.op.opd_nm)
        if optics.modes is not None:
            delay += jnp.ptp(optics.modes.opd())
        return delay

    def expose(
        self,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
    ):
        """Return expected electrons on NRS1 and NRS2 and the shared optical budget.

        Build the pupil with this instrument's telescope method.
        Each point's flux times spectral_weights gives electrons per bin
        before the slicer. Include area, efficiency, duration and bin width
        once. Supply a BandRule for continuous spectra or lines=True with
        discrete wavelengths in nm. Background and pixel status belong
        to the detector.
        """
        angle, optics = optics
        if not sources or any(s.spectral_weights is None for s in sources):
            raise ValueError("supply the expected electrons in every spectral bin")
        positions = jnp.stack([s.position_arcsec for s in sources]) - jnp.asarray(
            pointing_arcsec
        )
        counts = jnp.stack([s.flux * s.spectral_weights for s in sources], axis=1)
        fields = eqx.Partial(_incident, self.camera, optics, positions)
        counts = refuse_if(
            abs(self.pupil_angle_deg() - angle) > roundoff(180.0, n_ops=32),
            counts,
            "reorient telescope after sky calibration change",
        )
        delay = self.pupil_delay_nm(optics, positions)
        frames, budget = self.camera.band_image(
            fields, rule, counts, lines=lines, pupil_delay_nm=delay, plan=plan
        )
        return dict(zip(("NRS1", "NRS2"), frames, strict=True)), budget


def _incident(camera, optics, positions, nm):
    """Measure the finite-grid loss from a separate pupil propagation."""
    grid = camera.cells()
    wide = PixelGrid.regular(
        tuple(n + 2 for n in grid.shape),
        grid.step,
        "arcsec",
        center=(grid.center_x + 1, grid.center_y + 1),
    )

    def point(position):
        xy = camera.sky_to_slicer(position, nm)
        light = optics.focal_field(xy, None, nm, grid)
        pupil, focus, _ = optics._exit_field(
            optics.path, optics._incident()[0], xy, nm, wide, optics._opd_nm(), None
        )
        reference = focus.evaluate(pupil, nm).data[1:-1, 1:-1]
        return light, pupil.energy() - (abs(reference) ** 2).sum() * grid.pixel_area

    fields, tail = eqx.filter_vmap(point)(positions)
    if fields.data.shape[1] != 1:
        raise ValueError("supply a scalar telescope path per point")
    field = FocalField(
        fields.data[:, 0],
        fields.weights[:, 0],
        jnp.bitwise_or.reduce(fields.status, 0),
        grid,
        fields.cutoff,
    )
    return field, tail
