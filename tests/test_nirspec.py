"""IFU geometry selection and optical signs in a unit-magnification relay."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.modeling import models
from hwoutils.constants import deg2rad, nm2m
from hwoutils.testing import ulps

from instrumentarium.nirspec import nirspec_files, read_nirspec_geometry


@pytest.mark.float64_only(reason="double precision optical reader")
def test_entrance_and_camera():
    """Fails if the chip is reversed once, the two epochs mix, or units leak.

    The synthetic focal plane maps (x,y) to (2x+1, 3y-4). Chip two
    reverses both coordinates about the center of a 2048-square chip.
    Identity fore optics leave the slice axes and sizes unchanged.
    """
    names = nirspec_files("G140H", 1321)
    assert "chromcorr" not in names
    assert names["ifuslicer"] == "jwst_nirspec_ifuslicer_0015.asdf"
    assert names["ifupost"] == "jwst_nirspec_ifupost_0016.asdf"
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
    meta = SimpleNamespace(instrument=SimpleNamespace(filter="F100LP", grating="G140H"))
    refs = dict(
        camera=SimpleNamespace(model=identity),
        collimator=SimpleNamespace(model=identity),
        fpa=SimpleNamespace(
            nrs2_model=(models.Scale(2) | models.Shift(1))
            & (models.Scale(3) | models.Shift(-4))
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
        ifufore=SimpleNamespace(model=passthrough),
        ote=SimpleNamespace(model=identity),
        wavelengthrange=SimpleNamespace(
            waverange_selector=["F100LP_G140H"],
            order=[-1],
            wavelengthrange=[[1.0e-6, 2.0e-6]],
        ),
    )
    opened = {names[k]: value for k, value in refs.items()}
    args, used = read_nirspec_geometry(opened, "G140H", "NRS2", context=1321)
    assert set(used) == set(opened)
    assert args["dispersion_per_nm"] == 12000 * nm2m
    np.testing.assert_array_max_ulp(
        args["angles_rad"], np.array([1.0, -2.0, 0.0, 0.5]) * deg2rad
    )
    # The fifth-order solve spans a full chip. Bound numerical error by
    # 1e-7 pixel, five orders tighter than the optical approximation.
    np.testing.assert_allclose(
        args["camera"][0, :3], [[4095, 6137], [-2, 0], [0, -3]], rtol=0, atol=1.0e-7
    )
    np.testing.assert_allclose(
        args["incident"][7, :3],
        [[0.7, 0], [0.1, 0], [0, 3]],
        rtol=0,
        atol=ulps(128, 3.0),
    )
    with pytest.raises(KeyError, match="ifupost"):
        read_nirspec_geometry(opened, "G140H", "NRS2")


def test_coverage():
    """Fails if short spectra are extrapolated across the detector gap."""
    for mode in ("PRISM", "G395M"):
        with pytest.raises(ValueError, match="coverage"):
            read_nirspec_geometry({}, mode, "NRS2")
