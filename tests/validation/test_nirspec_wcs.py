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

from instrumentarium.nirspec import nirspec_files, read_nirspec_geometry

if not os.environ.get("NIRSPEC_CRDS_DIR"):
    pytest.skip(
        "set NIRSPEC_CRDS_DIR for the external IFU reference suite",
        allow_module_level=True,
    )

from coronachrome import GratingGeometry, SlicerTrain, slicer_response
from hwoutils.constants import arcsec2rad, nm2m
from optixstuff.grids import PixelGrid
from optixstuff.light import FocalField
from physicaloptix import SlicerRelay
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
        assert set(used) == set(opened)
        g = GratingGeometry(**args)
        errors = _distances(g, jnp.asarray(i), jnp.array(row))
        assert np.all(np.array(errors) <= [0.01, 0.01, 0.001]), (mode, chip, errors)
        if mode == "G395H":
            _check_seam(g, chip)


def _check_seam(g, chip):
    """A square pupil illuminates the seam between slices 0 and 2.

    Compare the two transmitted powers to direct pupil integrals within
    0.001 of incident light. The brighter central pixel must be inside
    the three by three patch around the ray on either detector.
    """
    pupil = (16.6, 7.9)
    zero = np.zeros((30, 2))
    relay = SlicerRelay(
        [pupil] * 30,
        zero,
        zero,
        pupil,
        np.zeros((2, 2)),
        np.zeros((30, 2, 2)),
        zero[:, 0],
    )
    sky = PixelGrid.regular((226, 226), 0.025, "arcsec")
    train = SlicerTrain.from_calibration(g, relay, sky, (276, 40), (128, 40))
    nm, expected = [(3440.0, [0.38748, 0.38747]), (4630.0, [0.37630, 0.37636])][
        chip - 1
    ]
    x, y = sky.regular_axes()
    cx, cy = train.slicer.facets.centers_arcsec[0]
    seam = cx + train.slicer.facets.size_arcsec[0, 0] / 2
    d = 6.5 * arcsec2rad / (nm * nm2m)
    wave = d * jnp.sinc(d * (x - seam)) * jnp.sinc(d * (y[:, None] - cy))
    field = FocalField(wave[None] + 0j, [1.0], 0, sky, 12.0)
    a, b = (round(float(z)) for z in g.detector(0, 0.0, 0.0, nm))
    tile = PixelGrid.regular((3, 3), g.pixel_arcsec, "arcsec", center=(1 - a, 1 - b))
    power, image, integrated = _measure(train, field, jnp.asarray(nm), tile)
    np.testing.assert_allclose(power, expected, rtol=0, atol=0.001)
    assert image[1, 1] > 0.1 * image.max() > 0
    assert integrated[1, 1] > 0.1 * integrated.max() > 0


@eqx.filter_jit
def _measure(train, field, nm, tile):
    """Check both direct density and integrated pixels on one prescription."""
    prepared = train.prepare(field.data, nm)
    waves = train.waves(prepared, nm, tile)
    density = abs(jnp.einsum("s,syx->yx", train.relay.phase(nm), waves[:, 0])) ** 2
    table = slicer_response(train, prepared, nm, box=(3, 3))
    return (abs(prepared[::2][:2]) ** 2).sum((1, 2, 3)), density, table.boxes[0, 0]
