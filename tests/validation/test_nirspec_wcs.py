"""Check public reference files with the two optical libraries installed.

Set NIRSPEC_CRDS_DIR to a directory of the ASDF basenames returned by
nirspec_files for both gratings and install stdatamodels with its ASDF extensions. These
are calibration files only. No exposure, archive query or download is
needed. This cross-package validation is separate from the unit suite.
"""

import os
from contextlib import ExitStack
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff.spectral import Band
from physicaloptix import PointSource

from instrumentarium.nirspec import NIRSpec
from instrumentarium.nirspec_files import nirspec_files


def _calibrate(grating, band=None):
    """Read one grating from the public reference files."""
    if not os.environ.get("NIRSPEC_CRDS_DIR"):
        pytest.skip("requires the open reference files")
    dm = pytest.importorskip("stdatamodels.jwst.datamodels")
    directory = Path(os.environ["NIRSPEC_CRDS_DIR"])
    with ExitStack() as stack:
        files = {
            n: stack.enter_context(dm.open(str(directory / n)))
            for n in nirspec_files(grating).values()
        }
        return NIRSpec.from_calibration(
            files, grating=grating, band=band, work_bytes=245 << 20
        )


@pytest.fixture(scope="module")
def instrument():
    """Calibrate once from the public reference files."""
    return _calibrate("G395H")


@pytest.mark.medium(reason="read eleven reference files and draw two lines")
@pytest.mark.float64_only(reason="subpixel optical geometry")
def test_g235h_line_places():
    """Fails for the files of another grating or a line on the wrong side of its slit.

    The jwst 3.0.0 IFU rays on NRS2 allow 0.01 pixel. At the edges of a slice
    the slit cuts the image of the point, so its line stays nearer to the
    middle than the edge itself, by the same amount on both sides.
    """
    instrument = _calibrate("G235H", Band(2950.0, 3100.0))
    c = instrument.camera
    g = c.geometry
    for s, v, nm, x, y in [
        (0, -0.45, 2960.0, 1244.53853769, 814.67750713),
        (14, 0.225, 3090.0, 1540.43285806, 451.56679120),
    ]:
        np.testing.assert_allclose(
            g.slit_to_pixel(g.chips[1], s, 0.0, v, nm), [x, y], atol=0.01, rtol=0
        )
    nm = jnp.asarray(3025.0)
    optics = instrument.telescope(np.ones((128, 128)), 6.5)
    centers, size, _ = g._layout()
    origin = c.sky_to_slicer(jnp.zeros(2), nm)
    slope = jax.jacfwd(lambda xy: c.sky_to_slicer(xy, nm))(jnp.zeros(2))
    i = int(jnp.argmin(abs(centers[:, 0])))
    draw = eqx.filter_jit(lambda xy: instrument.line_moments(optics, xy, nm, 5.0))
    middles = []
    for u in (-0.5, 0.5):
        at = centers[i] + jnp.array([u * size[i, 0], -0.1]) - origin
        middles.append(float(draw(jnp.linalg.solve(slope, at))["NRS2"][1][i]))
    left, right = (
        float(g.slit_to_pixel(g.chips[1], i, u, 0.0, nm)[0]) for u in (-0.5, 0.5)
    )
    assert 0 < middles[0] < (left - right) / 2
    np.testing.assert_allclose(sum(middles), 0.0, rtol=0, atol=0.01)


@pytest.mark.medium(reason="read eleven reference files and image both chips")
@pytest.mark.float64_only(reason="subpixel optical geometry")
def test_public_rays(instrument):
    """Fails for a pixel translation, a second flip or ignored chromatic offset.

    The jwst 3.0.0 IFU rays on both chips allow 0.01 pixel in projection.
    The sky origin moves more than ten milliarcseconds across this band.
    """
    c = instrument.camera
    g = c.geometry
    rays = [
        (0, -0.45, 2965.32535343, 429.55553109, 823.65671371),
        (14, 0.225, 4954.32261051, 1155.80729225, 453.05434162),
    ]
    for chip, (s, v, nm, x, y) in zip(g.chips, rays, strict=True):
        np.testing.assert_allclose(
            g.slit_to_pixel(chip, s, 0.0, v, nm), [x, y], atol=0.01, rtol=0
        )
    # jwst 3.0.0 slicer_to_msa | ifu_msa_to_oteip | oteip_to_chromcorr
    # | oteip_to_v23, inverted at the 4.07 um reference plus (1,0).
    # Symmetric 1 mas differences give negative parity and -41.0262 deg
    # toward V2 from V3 along the slit. Its opposite is SIAF NRS_FULL_IFU
    # V3IdlYAngle (138.97165 deg, PRDOPSSOC-073). Allow 0.1 deg.
    sky = np.array([1.0, 0.0])
    angle, ota = instrument.telescope(np.ones((128, 128)), 6.5)
    assert abs(angle - (-41.0262)) < 0.1
    for nm, xy in [
        (2900.0, [-0.75848465, -0.65791228]),
        (5200.0, [-0.76873948, -0.67569264]),
    ]:
        at = c.sky_to_slicer(sky, nm)
        moved = c.sky_to_slicer(sky - [0.004, -0.003], nm)
        np.testing.assert_allclose(at, xy, rtol=0, atol=0.0005)
        np.testing.assert_allclose(
            moved - at, [0.0010565, 0.0048995], rtol=0, atol=0.00001
        )

    # A three percent field error was once mistaken for finite coverage.
    def dim(nm):
        field, tail = ota.slicer_field(c.sky_to_slicer(sky, nm), nm, c.cells())
        return eqx.tree_at(lambda f: f.data, field, field.data * 0.97), tail

    with pytest.raises(eqx.EquinoxRuntimeError, match="unit power"):
        jax.block_until_ready(
            c.band_image(dim, np.array([3440.0]), jnp.ones((1, 1)), lines=True)
        )
    frames, budget = instrument.expose(
        (angle, ota),
        [PointSource(sky, spectral_weights=[1.0, 1.0])],
        np.array([3440.0, 4630.0]),
        lines=True,
    )
    assert all(image.sum() > 0.5 for image in frames.values())
    shift = np.array([0.004, -0.003])
    same, _ = instrument.expose(
        (angle, ota),
        [PointSource(sky + shift, spectral_weights=[1.0, 1.0])],
        np.array([3440.0, 4630.0]),
        pointing_arcsec=shift,
        lines=True,
    )
    for name in frames:
        np.testing.assert_allclose(frames[name], same[name], atol=1.0e-10, rtol=0)
    assert abs(budget["balance"]) < 0.002 and 0 < budget["entrance_grid"] < 0.1


@pytest.mark.slow(reason="compile the calibrated response and its count transpose")
@pytest.mark.float64_only(reason="coherent optical calibration")
def test_spectral_response(instrument):
    """Fails if patches retain the old flux or survive a pupil or pointing change."""
    optics = instrument.telescope(np.ones((64, 64)), 6.5)
    nm = np.array([3440.0, 3441.0])
    xy = jnp.array([0.04, -0.06])

    def source(counts):
        return [PointSource(xy, spectral_weights=counts)]

    response = instrument.response(
        optics, source(jnp.array([1.0, 0.0])), nm, lines=True
    )

    def image(counts):
        frames, _ = instrument.expose(
            optics, source(counts), nm, lines=True, response=response
        )
        return frames["NRS1"]

    flux = jnp.array([0.2, 1.0])
    fresh, _ = instrument.expose(optics, source(flux), nm, lines=True)
    cached, back = jax.vjp(image, flux)
    light = fresh["NRS1"]
    assert float(abs(cached - light).max()) < ulps(2048, float(light.max()))
    weight = jnp.sin(jnp.arange(light.shape[1]) * 0.7)
    expected = jnp.sum(light * weight)
    slope = back(jnp.broadcast_to(weight, light.shape))[0]
    np.testing.assert_allclose(
        jnp.vdot(slope, flux), expected, atol=ulps(2048, 1.0), rtol=0
    )

    moved = eqx.tree_at(
        lambda m: m.camera.relay.slice_piston_nm, instrument, jnp.ones(30)
    )
    angle, ota = optics
    dim = eqx.tree_at(lambda o: o.entrance.data, ota, 0.99 * ota.entrance.data)
    for model, telescope, shift, bins in [
        (instrument, optics, (0.001, 0.0), nm),
        (moved, optics, (0.0, 0.0), nm),
        (instrument, optics, (0.0, 0.0), nm + 0.01),
        (instrument, (angle, dim), (0.0, 0.0), nm),
    ]:
        with pytest.raises(ValueError, match="stale"):
            model.expose(
                telescope,
                source(flux),
                bins,
                lines=True,
                response=response,
                pointing_arcsec=shift,
            )
    with pytest.raises(ValueError, match="stale"):
        instrument.expose(
            optics,
            source(flux),
            nm,
            lines=True,
            response=response,
            plan=(((0,), len(nm), 6),),
        )
