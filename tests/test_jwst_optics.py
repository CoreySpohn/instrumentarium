"""Pointing and measured paths in the entrance pupil of the JWST imagers."""

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, m2nm
from optixstuff import Band, PixelGrid

from instrumentarium import NIRCamInputs, NIRISSInputs
from instrumentarium.jwst_files import _MAP_WIDTH_M
from instrumentarium.nircam_optics import nircam_optics
from instrumentarium.niriss_optics import niriss_optics


@pytest.mark.float64_only(reason="sampled optical fields")
@pytest.mark.parametrize("camera", ["NIRCam", "NIRISS"])
def test_entrance_tilt_is_a_source(camera):
    """Fails if a camera projects the V2,V3 path onto reversed axes.

    Ideal +y is 30 degrees from V3 toward V2, and parity is negative.
    Allow 1% of the peak for interpolation of the rotated path.
    """
    x, y = PixelGrid.pupil(32).coordinates()
    pupil = jnp.asarray(x**2 + y**2 < 0.4**2, dtype=float)
    band = Band(4000.0, 4200.0)
    grid = PixelGrid.regular((15, 15), 0.03, "arcsec")
    options = dict(n_ote_modes=0, n_si_modes=0)

    def image(offset, path=None):
        if camera == "NIRCam":
            inputs = NIRCamInputs(
                pupil, _MAP_WIDTH_M, v3_idl_y_angle_deg=30.0, ote_opd_nm=path
            )
            optic = nircam_optics(
                inputs, band, grid.basis, si_tilt_reference_nm=None, **options
            )
        else:
            inputs = NIRISSInputs(pupil, 30.0, None, path)
            optic = niriss_optics(inputs, band, grid.basis, **options)
        return optic.columns(jnp.asarray(offset), None, [4100.0], grid).data

    v2, v3 = 0.09, -0.04
    path = -(x * v2 + y * v3) * _MAP_WIDTH_M * arcsec2rad * m2nm
    c, s = np.sqrt(3) / 2, 0.5
    source = image((-c * v2 + s * v3, s * v2 + c * v3))
    np.testing.assert_allclose(
        image((0.0, 0.0), path), source, rtol=0, atol=0.01 * source.max()
    )
