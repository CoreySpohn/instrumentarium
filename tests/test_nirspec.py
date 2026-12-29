"""IFU geometry selection and optical signs in a unit-magnification relay."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.modeling import models
from hwoutils.constants import deg2rad, nm2m
from hwoutils.testing import ulps

from instrumentarium.nirspec_files import nirspec_files, read_nirspec_geometry


@pytest.mark.float64_only(reason="double precision optical reader")
def test_entrance_and_camera():
    """Fails if the chip is reversed once, the filter is wrong, or units leak.

    The synthetic focal plane maps (x,y) to (2x+1, 3y-4). Chip two
    reverses both coordinates about the center of a 2048-square chip.
    Identity fore optics leave the slice axes and sizes unchanged.
    """
    names = nirspec_files()
    table = dict(
        NO=np.arange(30),
        XC=np.arange(30) * 0.1,
        YC=np.zeros(30),
        SIZEX=np.full(30, 0.1),
        SIZEY=np.full(30, 3.0),
    )
    identity = models.Identity(2)
    passthrough = models.Mapping((0, 1), n_inputs=3)
    passthrough.inverse = models.Mapping((0, 1), n_inputs=3)
    blank = models.Polynomial2D(1)
    post = SimpleNamespace(
        linear=identity,
        xpoly=models.Polynomial2D(1, c1_0=1.0),
        ypoly=models.Polynomial2D(1, c0_1=1.0),
        xpoly_distortion=blank,
        ypoly_distortion=blank,
    )
    meta = SimpleNamespace(instrument=SimpleNamespace(filter="F290LP", grating="G395H"))
    refs = dict(
        camera=SimpleNamespace(model=identity),
        collimator=SimpleNamespace(model=identity),
        fpa=SimpleNamespace(
            nrs1_model=identity,
            nrs2_model=(models.Scale(2) | models.Shift(1))
            & (models.Scale(3) | models.Shift(-4)),
        ),
        disperser=SimpleNamespace(
            meta=meta,
            theta_x=1.0,
            theta_y=-2.0,
            theta_z=0.0,
            tilt_y=0.5,
            groovedensity=12000.0,
        ),
        ifuslicer=SimpleNamespace(model=identity, data=table),
        ifupost=SimpleNamespace(**{f"slice_{i}": post for i in range(30)}),
        fore=SimpleNamespace(model=passthrough, meta=meta),
        chromcorr=SimpleNamespace(model=models.Identity(3)),
        ifufore=SimpleNamespace(model=passthrough),
        ote=SimpleNamespace(model=identity),
        wavelengthrange=SimpleNamespace(
            waverange_selector=["F290LP_G395H"],
            order=[-1],
            wavelengthrange=[[2.87e-6, 5.27e-6]],
        ),
    )
    opened = {names[k]: value for k, value in refs.items()}
    g = read_nirspec_geometry(opened)
    assert g.groove_density_per_nm == 12000 * nm2m and g.diffraction_order == -1
    np.testing.assert_array_max_ulp(
        g.wheel_rad, np.array([1.0, -2.0, 0.0, 0.5]) * deg2rad
    )
    # The fifth-order solve spans a full chip. Bound numerical error by
    # 1e-7 pixel, five orders tighter than the optical approximation.
    np.testing.assert_allclose(
        g.chips[1].camera_coefficients[0, [0, 6, 1]],
        [[4095, 6137], [-2, 0], [0, -3]],
        rtol=0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        g.incident_coefficients[7, :3],
        [[0.7, 0], [0.1, 0], [0, 3]],
        rtol=0,
        atol=ulps(128, 3.0),
    )
    np.testing.assert_allclose(
        g.chips[0].camera_coefficients[0, [0, 6, 1]],
        [[0, 0], [1, 0], [0, 1]],
        rtol=0,
        atol=1.0e-7,
    )
    meta.instrument.filter = "F100LP"
    with pytest.raises(ValueError, match="F290LP"):
        read_nirspec_geometry(opened)
