"""Native NIRSpec rates on a small detector window."""

import numpy as np
import pytest
from astropy.io import fits

from instrumentarium.nirspec_rates import RATE_REJECT, predicted_rate, rate_pixels


def test_partial_ramp(tmp_path):
    """Fails if a late saturation loses the slope or a bad pixel gets weight."""
    dq = np.array(
        [[2, 3, 4, 1024, 2048, 1 << 13], [1 << 21, 1 << 23, 0, 0, 0, 0]],
        dtype=np.uint32,
    )
    rate = np.full(dq.shape, 8.0)
    photons = np.full_like(rate, 3.0)
    read = np.ones_like(rate)
    rate[1, 2] = np.nan
    photons[1, 3:] = [np.inf, 0.0, -0.5]
    path = tmp_path / "rate.fits"
    hdus = fits.HDUList([fits.PrimaryHDU()])
    hdus[0].header["DETECTOR"] = "NRS2"
    for name, data in dict(
        SCI=rate, DQ=dq, VAR_POISSON=photons, VAR_RNOISE=read
    ).items():
        hdus.append(fits.ImageHDU(data, name=name))
    hdus["SCI"].header["BUNIT"] = "DN/s"
    hdus.writeto(path)
    values, weights, header = rate_pixels(path)
    assert header["DETECTOR"] == "NRS2"
    expected = np.zeros_like(rate)
    expected[0, [0, 2]] = 1
    np.testing.assert_array_equal(weights, expected / 4)
    np.testing.assert_array_equal(values, expected * 8)
    assert rate_pixels(path, reject_bits=RATE_REJECT | 2)[1][0, 0] == 0
    relaxed = rate_pixels(path, reject_bits=0)[1]
    assert relaxed[0, 5] == 0.25 and relaxed[0, 1] == 0


def test_native_charge_response():
    """Fails for reversed taps or for gain applied in the wrong direction."""
    charge = np.zeros((5, 5))
    charge[2, 2] = 80.0
    kernel = [[0.125], [0.625], [0.25]]
    model = predicted_rate(charge, 5.0, 2.0, kernel)
    np.testing.assert_array_equal(model[:, 2], [0, 1, 5, 2, 0])
    assert model.sum() == 8.0
    with pytest.raises(ValueError, match="positive"):
        predicted_rate(charge, 5.0, 0.0, kernel)
