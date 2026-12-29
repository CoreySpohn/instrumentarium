"""Check public reference files with the two optical libraries installed.

Set NIRSPEC_CRDS_DIR to a directory of the ASDF basenames returned by
nirspec_files and install stdatamodels with its ASDF extensions. These
are calibration files only. No exposure, archive query or download is
needed. This cross-package validation is separate from the unit suite.
"""

import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from physicaloptix import PointSource

from instrumentarium.jwst_optics import relay, telescope
from instrumentarium.nirspec import NIRSpec
from instrumentarium.nirspec_files import nirspec_files


@pytest.mark.medium(reason="read eleven reference files and image both chips")
@pytest.mark.float64_only(reason="subpixel optical geometry")
def test_public_rays():
    """Fails for a pixel translation, a second flip or ignored chromatic offset.

    The jwst 3.0.0 IFU rays on both chips allow 0.01 pixel in projection.
    The sky origin moves more than ten milliarcseconds across this band.
    """
    if not os.environ.get("NIRSPEC_CRDS_DIR"):
        pytest.skip("requires the open G395H reference files")
    dm = pytest.importorskip("stdatamodels.jwst.datamodels")
    directory = Path(os.environ["NIRSPEC_CRDS_DIR"])
    with ExitStack() as stack:
        files = {
            n: stack.enter_context(dm.open(str(directory / n)))
            for n in nirspec_files().values()
        }
        instrument = NIRSpec.from_calibration(files)
    c = instrument.camera
    g = c.geometry
    # The shorter grid undersamples the one-sided stencil at the blue end.
    assert 152 < c._intervals <= 304
    with pytest.raises(ValueError, match="optical delay"):
        replace(c, _intervals=152).band_image(
            None, np.array([3000.0]), np.ones((1, 1)), lines=True
        )
    rays = [
        (0, -0.45, 2965.32535343, 429.55553109, 823.65671371),
        (14, 0.225, 4954.32261051, 1155.80729225, 453.05434162),
    ]
    for chip, (s, v, nm, x, y) in zip(g.chips, rays, strict=True):
        np.testing.assert_allclose(
            g.slit_to_pixel(chip, s, 0.0, v, nm), [x, y], atol=0.01, rtol=0
        )
    sky = np.zeros(2)
    offset = c.sky_to_slicer(sky, 5200.0) - c.sky_to_slicer(sky, 2900.0)
    assert np.linalg.norm(offset) > 0.01
    pupil = np.ones((128, 128))
    ota = telescope(pupil, 6.5, None, 0.0, np.eye(2))
    optics = relay(
        ota,
        [],
        pupil,
        g.band,
        n_ote_modes=0,
        n_si_modes=0,
        si_prefix="ifu",
        point_star_arcsec=0.0,
    )
    frames, budget = instrument.expose(
        optics,
        [PointSource(sky, spectral_weights=[1.0, 1.0])],
        np.array([3440.0, 4630.0]),
        lines=True,
    )
    assert all(image.sum() > 0.5 for image in frames.values())
    assert abs(budget["balance"]) < 0.002
