"""Check public reference files with the two optical libraries installed.

Set NIRSPEC_CRDS_DIR to a directory of the ASDF basenames returned by
nirspec_files and install stdatamodels with its ASDF extensions. These
are calibration files only. No exposure, archive query or download is
needed. This cross-package validation is separate from the unit suite.
"""

import os
from contextlib import ExitStack
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from instrumentarium.nirspec import NIRSpec, nirspec_files, read_nirspec_geometry

if not os.environ.get("NIRSPEC_CRDS_DIR"):
    pytest.skip(
        "set NIRSPEC_CRDS_DIR for the external IFU reference suite",
        allow_module_level=True,
    )

from coronachrome import GratingGeometry
from hwoutils.testing import ulps
from stdatamodels.jwst import datamodels as dm

# jwst 3.0.0 assign_wcs.nirspec.ifu, context 1584. At u = 0, the
# slit-to-detector and detector-to-slit directions are separate references.
# Grating, chip, slit, v, nm, column, row, recovered v, nm, V2, V3 (arcsec).
_RAYS = [
    (
        "G395H",
        1,
        0,
        -0.45,
        2965.32535343,
        429.55553109,
        823.65671371,
        -0.45002126435,
        2965.32428496,
        300.91006425,
        -499.28381463,
    ),
    (
        "G395H",
        2,
        14,
        0.225,
        4954.32261051,
        1155.80729225,
        453.05434162,
        0.22495495469,
        4954.32313635,
        298.90639795,
        -498.13052207,
    ),
    (
        "G395M",
        1,
        29,
        0.0,
        4070.0,
        982.20158915,
        1887.23265137,
        0.00000418515,
        4069.99844608,
        301.12635490,
        -497.11659529,
    ),
    (
        "PRISM",
        1,
        0,
        -0.45,
        976.0,
        620.79296215,
        815.24052919,
        -0.45006821480,
        975.98335182,
        300.92692840,
        -499.29220419,
    ),
    (
        "G140H",
        1,
        14,
        0.225,
        1305.82016107,
        1473.33604865,
        444.59210231,
        0.22495575302,
        1305.82130580,
        298.93527930,
        -498.14198948,
    ),
    (
        "G140H",
        2,
        29,
        0.0,
        1666.79600730,
        945.65904853,
        1900.49680214,
        0.00002506559,
        1666.79679007,
        301.14615711,
        -497.12285723,
    ),
]


@eqx.filter_jit
def _distances(g, i, ray):
    """Convert inverse differences to pixels by projection on the same slit."""
    v, nm, x, y, v0, nm0, p, q = ray
    xp, yp = g.detector(i, 0.0, v, nm)
    vv, ww = g.slit(i, x, y)
    p1, q1, _ = g.at_pixel(i, x, y)
    x0, y0 = g.detector(i, 0.0, v0, nm0)
    x1, y1 = g.detector(i, 0.0, vv, ww)
    return jnp.stack(
        [
            jnp.hypot(xp - x, yp - y),
            jnp.hypot(x1 - x0, y1 - y0),
            jnp.hypot(p1 - p, q1 - q),
        ]
    )


@pytest.mark.slow(reason="open six ASDF optical prescriptions including the prism")
@pytest.mark.float64_only(reason="subpixel optical geometry")
def test_public_rays():
    """Fails if the chip, order, scale or the inverse sky direction is wrong.

    Allow 0.01 pixel in either direction and one milliarcsecond on the sky.
    """
    directory = Path(os.environ["NIRSPEC_CRDS_DIR"])
    for mode, chip, i, *row in _RAYS:
        with ExitStack() as stack:
            opened = {
                name: stack.enter_context(dm.open(str(directory / name)))
                for name in nirspec_files(mode).values()
            }
            args, used = read_nirspec_geometry(opened, mode, f"NRS{chip}")
            if mode == "G395H" and chip == 1:
                instrument = NIRSpec.from_calibration(opened)
                facets = instrument.train.slicer.facets
                seam = (
                    facets.centers_arcsec[:1].at[0, 0].add(facets.size_arcsec[0, 0] / 2)
                )
                lines = np.array([3440.0, 4630.0])
                # Only the background contributes to the masked corner.
                corner = jnp.zeros((2048, 2048), bool).at[0, 0].set(True)
                images, loss = instrument.expose(
                    seam,
                    lines,
                    jnp.ones((2, 1)),
                    lines,
                    glow_e=dict.fromkeys(instrument.detectors, corner * 0.5),
                    bad=dict.fromkeys(instrument.detectors, corner),
                )
                assert loss["masked"] == 1 and all(
                    a[0, 0] == 0 for a in images.values()
                )
                np.testing.assert_allclose(
                    sum(t.sum() for t in images.values()) + sum(loss.values()),
                    3.0,
                    atol=ulps(512, 3.0),
                    rtol=0,
                )
                assert all(v >= 0 for v in loss.values())
        assert set(used) == set(opened)
        g = GratingGeometry(**args)
        errors = _distances(g, jnp.asarray(i), jnp.array(row))
        assert np.all(np.array(errors) <= [0.01, 0.01, 0.001]), (mode, chip, errors)
        if mode == "G395H":
            x, y = (round(float(z)) for z in g.detector(0, 0.0, 0.0, lines[chip - 1]))
            frame = images[f"NRS{chip}"]
            assert frame[y - 1 : y + 2, x - 1 : x + 2].max() > 0.1 * frame.max() > 0
