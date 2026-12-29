"""Synthetic NIRISS ramps and pipeline products."""

import numpy as np
import pytest
from astropy.io import fits
from chargedup import RampReadout
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps

from instrumentarium.jwst_files import open_slope_file
from instrumentarium.niriss_slopes import column_offsets, rapid_slopes


def test_clipped_photon_variance(tmp_path):
    """Fails if read noise alone gives a clipped photon estimate positive weight."""
    path = tmp_path / "rateints.fits"
    hdus = fits.HDUList([fits.PrimaryHDU()])
    hdus[0].header["INSTRUME"] = "NIRISS"
    hdus.append(fits.ImageHDU(np.array([[[-1.0, -1.0]]]), name="SCI"))
    hdus.append(fits.ImageHDU(np.array([[[4, 0]]], dtype=np.uint32), name="DQ"))
    hdus.append(fits.ImageHDU(np.array([[[0.0, 3.0]]]), name="VAR_POISSON"))
    hdus.append(fits.ImageHDU(np.ones((1, 1, 2)), name="VAR_RNOISE"))
    hdus.writeto(path)
    planes, _ = open_slope_file(path)
    np.testing.assert_array_equal(planes["dq"], [[[5, 0]]])
    weight = 1 / (planes["var_poisson"] + planes["var_rnoise"])
    np.testing.assert_array_equal(weight, [[[0.0, 0.25]]])


@pytest.mark.float64_only(reason="slope inference")
def test_rapid_slopes():
    """Fails if the bias survives or accumulated photon noise is independent."""
    groups = np.arange(1, 5)
    samples = 1000.0 + 12 * groups
    reads = np.column_stack([samples, samples + np.array([0, 10, 0, 0])])[:, None, :]
    options = dict(group_time_s=2.0, expected_e_per_group=12.0, read_noise_e_rms=4.0)
    slope, variance = rapid_slopes(RampReadout(4), reads, **options)
    # The second read has weight -0.1 in a four-sample line fit.
    np.testing.assert_allclose(slope, [[6.0, 5.5]], rtol=0, atol=ulps(16, 6.0))
    weights = np.array([-0.3, -0.1, 0.1, 0.3]) / 2
    covariance = 12 * np.minimum.outer(groups, groups) + 16 * np.eye(4)
    expected = weights @ covariance @ weights
    np.testing.assert_allclose(variance, expected, rtol=0, atol=ulps(16, expected))
    with pytest.raises(ValueError, match="NISRAPID"):
        rapid_slopes(RampReadout(4, 4), reads, **options)


@pytest.mark.float64_only(reason="posterior of column offsets")
def test_column_offsets():
    """Fails if columns share data, gaps count or an empty column loses its prior."""
    side = np.array([[1.0, np.nan, -3.0], [2.0, np.nan, 0.0]])
    precision = np.array([[1.0, 0, 1], [2.0, 0, 1]])
    mean, variance = column_offsets(side, precision, width_e_per_s=1.0)
    np.testing.assert_allclose(mean, [1.25, 0, -1], rtol=0, atol=ulps(16, 1.25))
    np.testing.assert_allclose(variance, [0.25, 1, 1 / 3], rtol=0, atol=ulps(16, 1.0))
    with pytest.raises(ValueError, match="precision"):
        column_offsets(side, -precision, width_e_per_s=1.0)


@pytest.mark.float32_only(reason="inference needs double precision")
def test_single_precision_inference():
    """Fails if a long ramp or its offset is fitted in single precision."""
    with pytest.raises(PrecisionError):
        rapid_slopes(
            RampReadout(2),
            np.ones((2, 1, 1)),
            group_time_s=1.0,
            expected_e_per_group=1.0,
            read_noise_e_rms=1.0,
        )
    with pytest.raises(PrecisionError):
        column_offsets([[1.0]], [[1.0]], width_e_per_s=1.0)
