"""A5: units of the keyed forward, through ``ObservationForward`` and the disk reader.

- The absolute scale: a 1 Jy flat-F_nu source through the mask-out Gaussian-pupil
  instrument gives ``gain * 1e-6 / (PHOTMJSR * PIXAR_SR)`` electrons per second in
  total, and the converted image sums to ``1e-6 / PIXAR_SR`` (MJy per steradian times
  the nominal pixel solid angle is the flux in MJy). Both are written from the header
  values and the source flux, never from the code's own conversion.
- A one-cell disk against a planet of equal node flux at the same off-grid position, on
  two sky-cell areas that both differ from ``PIXAR_SR``, with a coloured source,
  unequal node weights and a gain of 1.7.
"""

import dataclasses
from unittest import mock

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import keyed_fixture as kf
import numpy as np
import pytest
from hwoutils.conversions import arcsec_to_rad
from hwoutils.testing import ulps
from optixstuff import ZeroPoint
from optixstuff.grids import PixelGrid, SkyOrientation
from photomancy import image
from skyscapes.disk import AbstractDisk
from skyscapes.scene import Star

from instrumentarium import NRCALONG_F444W_MASK335R_HEADER

GAIN = 1.7
HEADER = dataclasses.replace(NRCALONG_F444W_MASK335R_HEADER, gain_e_per_dn=GAIN)
JANSKY_MJY = 1e-6  # one jansky in megajansky
ANCHOR_RTOL = 1e-4  # the spec: anchors to 1e-4
IMAGE_RTOL = 1e-6  # the spec: images to 1e-6 of the peak

ROLL_DEG = 17.0
OFFSET_MAS = (11.0, -7.0)
CELL_EAST = 0.12  # arcsec east of the star, 3 cells of 0.04 or 1 cell of 0.12


def _star(jy):
    """A tabulated star of flux densities ``jy`` (Jy) at knots 100 nm apart.

    The knots are dense and the table is cubic, so a flat-F_nu spectrum (photon flux
    density proportional to 1/lambda) is reproduced to a few parts in 1e7. A two-knot
    linear table would lie a few percent above the curve between its knots.
    """
    knots = jnp.arange(2800.0, 3801.0, 100.0)
    values = jnp.asarray(jy, dtype=float) * jnp.ones((knots.size, 1))
    return Star(
        wavelengths_nm=knots,
        times_d=jnp.zeros(1),
        flux_density_jy=values,
        interpolation_method="cubic",
    )


# ------------------------------------------------------------------ absolute scale


def _total(header, shape, *, electrons, weights_twice=False):
    """The sum of one image of a 1 Jy flat-F_nu star at the optical axis.

    ``electrons`` reads the electron rate (the data conversion is replaced by the
    identity); otherwise the converted image in MJy per steradian.
    """
    built = kf.gaussian_instrument(
        header=header, throughput=kf.RAMP, detector_shape=(48, 48)
    )
    centre = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    model, data = kf.one_row(
        built,
        kf.scene(star=_star(1.0)),
        roll_deg=0.0,
        offset_mas=(0.0, 0.0),
        grid=kf.crop(shape, centre, kf.DIAG_BASIS),
    )
    weights = model.samplings[0].quadrature.weights_nm[0]
    patches = []
    if electrons:
        patches.append(mock.patch.object(ZeroPoint, "to_data", lambda self, r: r))
    if weights_twice:
        original = ZeroPoint.with_reference_fraction

        def doubled(self, fraction):
            zero_point = original(self, fraction)
            gain = zero_point.node_gain * weights / jnp.mean(weights)
            return eqx.tree_at(lambda z: z.node_gain, zero_point, gain)

        patches.append(mock.patch.object(ZeroPoint, "with_reference_fraction", doubled))
    for patch in patches:
        patch.start()
    try:
        return float(np.sum(kf.images(model, data)[0]))
    finally:
        for patch in patches:
            patch.stop()


def _anchor_errors(header=HEADER, **kwargs):
    """Relative errors of the electron and data anchors on two crop sizes.

    The expected values come from the header values and the source flux alone.
    """
    photmjsr, pixar_sr = (
        NRCALONG_F444W_MASK335R_HEADER.photmjsr,
        NRCALONG_F444W_MASK335R_HEADER.pixar_sr,
    )
    electron_rate = GAIN * JANSKY_MJY / (photmjsr * pixar_sr)
    data_sum = JANSKY_MJY / pixar_sr
    return {
        (shape, name): total / expected - 1.0
        for shape in ((24, 24), (40, 40))
        for name, expected, electrons in (
            ("electrons", electron_rate, True),
            ("data", data_sum, False),
        )
        for total in (_total(header, shape, electrons=electrons, **kwargs),)
    }


@pytest.mark.medium(reason="compiles the keyed forward for two crops and two routes")
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_absolute_scale_matches_the_primitives():
    """A5: one jansky gives ``gain * 1e-6 / (PHOTMJSR * PIXAR_SR)`` e/s in total.

    The converted image sums to ``1e-6 / PIXAR_SR``.

    Truth source: the header ``PHOTMJSR`` and ``PIXAR_SR``, the gain of 1.7 and a
    star of 1 Jy at every wavelength, entered as the algebra of the units (electrons
    per second are the data number rate times the gain, the data number rate is the
    surface brightness over ``PHOTMJSR``; the flux in MJy is the summed surface
    brightness times the pixel solid angle). The instrument has no mask, a Gaussian
    pupil whose point spread function has no wings and a throughput ramp, so the node
    responses and the node weights are unequal. The crop is 24 by 24 or 40 by 40
    pixels: the point spread function is 1.6 pixels wide, so the enclosed fraction is
    one on both and the two sums agree to the same tolerance (measured 3e-7 on both).
    Tolerance basis: 1e-4, the spec value (the measured error is 3e-7, set by the cubic
    table that stands for the flat-F_nu spectrum).
    Fails if: the gain is one (electron error 0.41), the quadrature weights are applied
    twice (0.057 on both) or the conversion carries a pixel solid angle 1 percent off
    (0.0099 on the data); the mutants below.
    """
    errors = _anchor_errors()
    assert max(abs(e) for e in errors.values()) < ANCHOR_RTOL


def test_an_anchor_with_the_gain_set_to_one_fails():
    """The failing mutant of the electron anchor: the code's gain is one."""
    errors = _anchor_errors(dataclasses.replace(HEADER, gain_e_per_dn=1.0))
    assert max(abs(e) for k, e in errors.items() if k[1] == "electrons") > 0.3
    assert max(abs(e) for k, e in errors.items() if k[1] == "data") < ANCHOR_RTOL


def test_an_anchor_with_the_weights_applied_twice_fails():
    """The failing mutant of both anchors: node gains multiplied by their weights."""
    errors = _anchor_errors(weights_twice=True)
    assert max(abs(e) for e in errors.values()) > 0.01


def test_an_anchor_with_another_pixel_solid_angle_fails():
    """The failing mutant of the data anchor: another ``PIXAR_SR`` in the code."""
    errors = _anchor_errors(
        dataclasses.replace(HEADER, pixar_sr=1.01 * HEADER.pixar_sr)
    )
    assert max(abs(e) for k, e in errors.items() if k[1] == "data") > 0.005


# ---------------------------------------------------------------- disk versus planet


def _planet_scene():
    """A coloured star and a face-on companion 0.12 arcsec east, coloured too."""
    star = Star(
        wavelengths_nm=jnp.array([2800.0, 3200.0, 3800.0]),
        times_d=jnp.zeros(1),
        flux_density_jy=jnp.array([[3.0], [1.0], [0.4]]),
        interpolation_method="linear",
    )
    return kf.scene(
        separation_arcsec=CELL_EAST, pa_deg=90.0, star=star, colour=[0.6, 0.3, 0.1]
    )


def _node_flux(scene, model):
    """The companion's node-effective flux density, one value per node."""
    sampling = model.samplings[0]
    read = scene.sources(sampling.quadrature, sampling.resolution, 0.0)
    return sampling.quadrature.nodes_nm[0], read.planets[0, :, 0, 0]


def _disk_scene(star_only, nodes, flux, step_arcsec):
    """The star alone plus one lit cell whose flux at each node is ``flux``.

    The radiance is the flux over the cell solid angle ``step**2``, so the cell and the
    planet carry the same total flux at every node.
    """
    cell_sr = float(arcsec_to_rad(step_arcsec)) ** 2

    class Cell(AbstractDisk):
        flux_scale: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(1.0))

        def _photon_radiance_at(self, wavelength_nm, time_d, east, north, *, star, **_):
            inside = (jnp.abs(east - CELL_EAST) < 0.015) & (jnp.abs(north) < 0.015)
            level = jnp.interp(wavelength_nm, nodes, flux) / cell_sr
            return level[..., None, None] * inside

    return eqx.tree_at(lambda s: s.disk, star_only, Cell(), is_leaf=lambda x: x is None)


def _sky_grid(step_arcsec):
    n = 2 * round(CELL_EAST / step_arcsec) + 1
    return PixelGrid.regular(
        (n, n), step_arcsec, "arcsec", orientation=SkyOrientation(0.0)
    )


def _rows(step_arcsec):
    """The planet-minus-star and the disk-minus-star image, and their peak."""
    built = kf.gaussian_instrument(header=HEADER)
    grid = kf.crop((33, 33), (16.4, 15.7), kf.DIAG_BASIS)
    planet = _planet_scene()
    star_only = kf.scene(star=planet.star)
    kwargs = dict(roll_deg=ROLL_DEG, offset_mas=OFFSET_MAS, grid=grid)
    model, data = kf.one_row(built, planet, **kwargs)
    nodes, flux = _node_flux(planet, model)
    with_planet = kf.images(model, data)[0]
    bare_model, bare_data = kf.one_row(built, star_only, **kwargs)
    bare = kf.images(bare_model, bare_data)[0]
    disk = _disk_scene(star_only, nodes, flux, step_arcsec)
    disk_model, disk_data = kf.one_row(built, disk, **kwargs)
    assert np.array_equal(disk_model.samplings[0].quadrature.nodes_nm, [nodes])
    with_disk = kf.images(disk_model, disk_data, sky_grid=_sky_grid(step_arcsec))[0]
    signal = with_planet - bare
    return signal, with_disk - bare, float(np.max(np.abs(with_planet)))


@vv.case("scene-fits", "code-verification", basis="floating-point")
@vv.seam("skyscapes", "instrumentarium")
@pytest.mark.medium(
    reason="compiles the keyed forward for three scenes at each cell size"
)
@pytest.mark.parametrize("step_arcsec", [0.04, 0.12])
def test_a_one_cell_disk_equals_the_planet_of_equal_node_flux(step_arcsec):
    """A5: the disk cell and the planet make the same image beside the same star.

    Truth source: the planet row, which reads the node flux directly; the disk carries
    that flux per node divided by the sky cell solid angle, so the cell solid angle
    (0.04 or 0.12 arcsec on a side; the detector pixel is 0.0624 by 0.0631) must cancel.
    The source is coloured (three knots, contrast 0.6, 0.3 and 0.1), the three nodes
    have unequal weights and responses, the gain is 1.7, and the position (roll 17
    degrees, dither 11 and -7 mas) falls between detector pixels. The compared
    images are the rows minus the star-only row.
    Tolerance basis: 1e-6 of the peak of the image with the planet, the spec value, and
    not below 64 ulp in float64 (measured 2e-16 of the peak in float64).
    Fails if: the detector pixel solid angle replaces the cell solid angle (the mutant
    below), or the cell is not rendered.
    """
    signal, disk, peak = _rows(step_arcsec)
    assert np.max(np.abs(signal)) > 0.1 * peak
    atol = max(IMAGE_RTOL * peak, float(ulps(64, peak)))
    np.testing.assert_allclose(disk, signal, rtol=0, atol=atol)


@pytest.mark.parametrize("step_arcsec", [0.04, 0.12])
def test_a_disk_with_the_detector_pixel_area_fails(step_arcsec):
    """The failing mutant of the disk: cells carry the detector pixel solid angle."""
    original = image._disk_cells

    def pixel_area(scene, nodes, grid, time_d, sources):
        cells = original(scene, nodes, grid, time_d, sources)
        return cells * HEADER.pixar_sr / grid.cell_area("sr")

    with mock.patch.object(image, "_disk_cells", pixel_area):
        with pytest.raises(AssertionError):
            test_a_one_cell_disk_equals_the_planet_of_equal_node_flux(step_arcsec)
