"""G395H image slicer with two science detectors.

Frames and signs
----------------
Source angles are V2 and V3 in arcsec from the IFU reference at midband.
A positive pointing is subtracted from all sources. The rectified focal
axes are across and along a slice. Supply telescope optics on these axes.
Columns and rows are zero based. The calibration reverses both NRS2 axes
once. Wavelength increases toward larger science columns on both chips.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from coronachrome import SlicerSpectrograph, TraceGeometry
from hwoutils.short_read import ShortRead
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField
from physicaloptix import PointSource, SlicerRelay
from physicaloptix.live import LiveOptics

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
            read=ShortRead(0.29, (224, 240), margin=8),
            box=(51, 29),
            samples=5,
            pupil_m=6.5,
        )
        return cls(
            SlicerSpectrograph.from_geometry(geometry, relay, **(settings | sampling))
        )

    def expose(
        self,
        optics: LiveOptics,
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
    ):
        """Return expected electrons on NRS1 and NRS2 and the shared optical budget.

        Build the pupil with jwst_optics.telescope and jwst_optics.relay.
        Each point's flux times spectral_weights gives electrons per bin
        before the slicer. Include area, efficiency, duration and bin width
        once. Supply a BandRule for continuous spectra or lines=True with
        discrete wavelengths in nm. Background and pixel status belong
        to the detector.
        """
        if optics.diameter_m > self.camera.pupil_m:
            raise ValueError(
                "set pupil_m to the telescope diameter for optical sampling"
            )
        if not sources or any(s.spectral_weights is None for s in sources):
            raise ValueError("supply the expected electrons in every spectral bin")
        positions = jnp.stack([s.position_arcsec for s in sources]) - jnp.asarray(
            pointing_arcsec
        )
        counts = jnp.stack([s.flux * s.spectral_weights for s in sources], axis=1)
        fields = eqx.Partial(_incident, self.camera, optics, positions)
        frames, budget = self.camera.band_image(fields, rule, counts, lines=lines)
        return dict(zip(("NRS1", "NRS2"), frames, strict=True)), budget


def _incident(camera, optics, positions, nm):
    grid = camera.cells()

    def point(position):
        xy = camera.sky_to_slicer(position, nm)
        return optics.focal_field(xy, None, nm, grid)

    fields = eqx.filter_vmap(point)(positions)
    if fields.data.shape[1] != 1:
        raise ValueError("supply a scalar telescope path per point")
    data = fields.data[:, 0]
    field = FocalField(
        data,
        fields.weights[:, 0],
        jnp.bitwise_or.reduce(fields.status, 0),
        grid,
        fields.cutoff,
    )
    power = (abs(data) ** 2).sum((1, 2)) * grid.pixel_area
    # The telescope normalizes its entrance pupil. Reject a finite field
    # missing more than five percent of its power in the wings.
    return field, jnp.clip(1 - power, 0, 0.05)
