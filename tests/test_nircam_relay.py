"""The band relay of the observation builder against one ``build_nircam`` path per node.

Truth sources and tolerance bases:

- Identity with the per-node construction. The relay with a sampled stop and the
  per-node science tables must reproduce ``nircam_band_image`` of ``test_band_oracle``
  (the same stage arithmetic, one path per node) for a configuration with the focal
  mask, Lyot stop, an SI OPD cube and an off-axis source. The two summation orders
  agree to roundoff.
- Linearity of the node sum: the gradient of a shared leaf through the band equals the
  weight-summed gradients of the one-node bands (exact-algebra).
- Checkpoint on and off are one computation: equal values and gradients.
- The detector +y convention: a source offset toward +y by m output samples displaces
  the image by m rows toward +row (shift theorem of the continuous Fourier transform; a
  sign error moves it the other way).
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import build_case, nircam_config
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from physicaloptix.elements import BandLimitedRoundMask
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from test_band_oracle import nircam_band_image, nircam_band_model

from instrumentarium import NIRCamBand, NIRCamInputs
from instrumentarium.nircam import mask_region

DIAMETER_M = 6.5
NPUP = 32
NODES_NM = (3000.0, 3600.0)
RAW_WEIGHTS = (2.0, 3.0)
SCALE = 0.0624
DET_NPIX = 9
OVERSAMPLE = 2
CORE_SIGMA = 7.015586669815619 / 0.6  # the second zero of J1, over 0.6


def _coords():
    return (np.arange(NPUP) - (NPUP - 1) / 2) / NPUP


def _pupil():
    x = _coords()
    xx, yy = np.meshgrid(x, x)
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.04) & (yy > 0)] = 0.0
    amp[(xx > 0.1) & (yy < -0.1) & (amp > 0)] = 0.5
    return amp


def _ote_opd():
    xx, yy = np.meshgrid(_coords(), _coords())
    return 300.0 * yy + 500.0 * xx * yy + 800.0 * xx**3


def _lyot():
    xx, yy = np.meshgrid(_coords(), _coords())
    lyot = ((xx**2 + yy**2) <= 0.42**2).astype(float)
    lyot[(xx > 0.3) & (np.abs(yy) < 0.05)] = 0.0
    return lyot


def _si_cube():
    xx, yy = np.meshgrid(_coords(), _coords())
    base = 400.0 * xx**2 - 250.0 * xx * yy + 600.0 * yy**3
    return np.stack([base, 0.7 * base[::-1, :] + 30.0 * xx])


def _support():
    _, yy = np.meshgrid(_coords(), _coords())
    support = np.ones((NPUP, NPUP))
    support[(yy < -0.25) & (yy > -0.35)] = 0.0
    return support


def _inputs():
    mask = BandLimitedRoundMask(
        sigma_per_arcsec=CORE_SIGMA, regions=(mask_region(0.1, 0.5, 0.2, None, 0.3),)
    )
    return NIRCamInputs(
        pupil_amplitude=jnp.asarray(_pupil()),
        pupil_diameter_m=DIAMETER_M,
        ote_opd_nm=jnp.asarray(_ote_opd()),
        focal_mask=mask,
        lyot_amplitude=jnp.asarray(_lyot()),
        si_support=jnp.asarray(_support()),
    )


def _config(**extra):
    kwargs = {
        "focal_mask": True,
        "lyot_stop": True,
        "si_wfe": True,
        "mask_oversample": 2,
        "source_position_arcsec": (0.13, -0.07),
    }
    kwargs.update(extra)
    return nircam_config(NODES_NM[0], SCALE, DET_NPIX, OVERSAMPLE, **kwargs)


def _ablated(**off):
    """``_inputs()`` with the named stages (``ote_opd_nm``, ``focal_mask``) dropped."""
    return dataclasses.replace(_inputs(), **{name: None for name in off})


def _band(nodes=NODES_NM, weights=RAW_WEIGHTS, cube="default"):
    cube = _si_cube() if isinstance(cube, str) else cube
    return NIRCamBand(wavelengths_nm=nodes, weights=weights, si_opd_nm=cube)


def test_relay_equals_nircam_band_image():
    """Use one rounding per pupil sample in each of the two Fourier sums.
    Their peak sets the absolute scale for cancellation in faint samples.
    """
    config, inputs, band = _config(), _inputs(), _band()
    reference = np.asarray(nircam_band_image(config, inputs, band).data)
    model, source = nircam_band_model(config, inputs, band)
    optical = model.image((source,))
    assert optical.reconstruction == "band_limited"
    eager = np.asarray(optical.data)
    np.testing.assert_allclose(
        eager, reference, atol=float(ulps(2 * NPUP, reference.max())), rtol=0
    )
    assert reference.max() > 0.0

    jitted = np.asarray(eqx.filter_jit(lambda m, s: m.image((s,)).data)(model, source))
    np.testing.assert_allclose(
        jitted, reference, rtol=0, atol=float(ulps(2 * NPUP, reference.max()))
    )


@pytest.fixture(
    params=["synthetic", pytest.param("public-bundle", marks=pytest.mark.slow)]
)
def band_inputs(request):
    """Use the small test pupil or the public NIRCam prescription bundle."""
    if request.param == "synthetic":
        return _inputs()
    return NIRCamInputs.from_bundle(request.getfixturevalue("nircam_bundle_dir"))


@vv.case("airy-fraunhofer", "code-verification")
def test_relay_sums_independent_nodes_on_one_sky_grid(band_inputs):
    """Truth is the weighted sum of two independent NIRCam propagations.

    The node grids must coincide with the reported detector geometry
    (1e-9 relative in angle, exact shape and center). Doubling one camera pitch
    must prevent the sum.

    Use one rounding per pupil sample in each of the two Fourier sums.
    Their peak sets the absolute scale for cancellation in faint samples.

    Args:
        band_inputs: Synthetic or exported NIRCam pupil inputs.
    """
    config = _config(focal_mask=False, lyot_stop=False, si_wfe=False)
    model, source = nircam_band_model(config, band_inputs, _band(cube=None))
    image = model.image(source)
    expected = np.zeros(image.grid.shape)
    for wl, weight in zip(NODES_NM, RAW_WEIGHTS, strict=True):
        node_config = config._replace(wavelength_nm=wl)
        path, entrance = build_case(node_config, band_inputs)
        field, _ = path.propagate(entrance)
        grid = field.grid.to_arcsec(wl)
        assert image.grid.shape == grid.shape
        assert image.grid.unit == grid.unit == "arcsec"
        assert (image.grid.center_x, image.grid.center_y) == (
            grid.center_x,
            grid.center_y,
        )
        np.testing.assert_allclose(image.grid.basis, grid.basis, rtol=1e-9, atol=0)
        expected += (
            weight / sum(RAW_WEIGHTS) * np.asarray(field.intensity().integrated().data)
        )
    np.testing.assert_allclose(
        image.data,
        expected,
        rtol=0,
        atol=float(ulps(2 * band_inputs.pupil_amplitude.shape[-1], image.data.max())),
    )

    wide_path, _ = build_case(
        node_config._replace(pixel_scale_arcsec=2 * SCALE), band_inputs
    )
    unequal = eqx.tree_at(
        lambda m: m.path.stage("science_focal").ops[-1],
        model,
        wide_path.stage("science_focal"),
    )
    with pytest.raises(ValueError, match=r"3000.*3600"):
        unequal.image(source)


def test_stage_names_and_zero_seams():
    model, _ = nircam_band_model(_config(), _inputs(), _band())
    assert [stage.name for stage in model.path.stages] == [
        "entrance_pupil",
        "ote_offset",
        "inversion",
        "focal_mask",
        "lyot_stop",
        "si_wfe",
        "si_offset",
        "science_focal",
    ]
    assert model.entrance_from_detector == ((1.0, 0.0), (0.0, -1.0))
    assert not np.any(np.asarray(model.path.stage("ote_offset").opd_nm))
    assert not np.any(np.asarray(model.path.stage("si_offset").opd_nm))


def test_the_relay_mask_nodes_are_planned_and_equal_the_unplanned_image():
    """Each node's mask has a row plan, and the planned relay is the Babinet relay.

    Fails if the relay is returned unplanned (no row plan) or the plan changes the
    image beyond round-off (the free domain gives the unplanned mask stage).
    """
    model, source = nircam_band_model(_config(), _inputs(), _band())
    masks = model.path.stage("focal_mask").ops
    window = masks[0].transmission.shape[0]
    assert all(m.row_plan is not None and 0 < len(m.row_plan) < window for m in masks)
    free = model.plan(PlanDomain(free=("focal_mask",)))
    assert all(m.row_plan is None for m in free.path.stage("focal_mask").ops)
    planned = np.asarray(model.image((source,)).data)
    unplanned = np.asarray(free.image((source,)).data)
    np.testing.assert_allclose(
        planned, unplanned, rtol=0, atol=float(ulps(4 * NPUP, planned.max()))
    )


def test_optional_stages_follow_the_inputs():
    config = _config(focal_mask=False, lyot_stop=False, si_wfe=False)
    model, _ = nircam_band_model(config, _inputs(), _band(cube=None))
    assert [stage.name for stage in model.path.stages] == [
        "entrance_pupil",
        "ote_offset",
        "inversion",
        "lyot_stop",
        "si_offset",
        "science_focal",
    ]


def _seam_point():
    rng = np.random.default_rng(0)
    return jnp.asarray(5.0 * rng.standard_normal((NPUP, NPUP)))


def _with_seam(model, offset):
    return eqx.tree_at(lambda m: m.path.stage("ote_offset").opd_nm, model, offset)


def test_the_offset_seam_changes_the_image():
    model, source = nircam_band_model(_config(), _inputs(), _band())
    base = np.asarray(model.image((source,)).data)
    moved = np.asarray(_with_seam(model, _seam_point()).image((source,)).data)
    assert np.abs(moved - base).max() > 1e-3 * base.max()


def _probe():
    n = DET_NPIX * OVERSAMPLE
    return jnp.asarray(np.random.default_rng(1).standard_normal((n, n)))


def test_shared_seam_gradient_is_the_sum_of_per_node_gradients():
    """The gradient passes through forward and adjoint row and column Fourier sums
    at two wavelengths; allow eight pupil-width sums at the peak gradient.
    """
    weights = np.asarray(RAW_WEIGHTS) / np.sum(RAW_WEIGHTS)
    cube = _si_cube()
    config, inputs, probe = _config(), _inputs(), _probe()
    offset = _seam_point()

    def grad(band):
        model, source = nircam_band_model(config, inputs, band)
        return jax.grad(
            lambda o: jnp.sum(probe * _with_seam(model, o).image((source,)).data)
        )(offset)

    full = grad(_band())
    parts = [
        grad(_band(nodes=(wl,), weights=(1.0,), cube=cube[k : k + 1]))
        for k, wl in enumerate(NODES_NM)
    ]
    summed = sum(w * part for w, part in zip(weights, parts, strict=True))
    scale = jnp.max(jnp.abs(summed))
    assert scale > 0.0
    np.testing.assert_allclose(full, summed, rtol=0, atol=float(ulps(8 * NPUP, scale)))


def test_checkpoint_on_and_off_agree_in_value_and_gradient():
    """Allow two pupil-width sums for the primal row and column transforms.

    Both wavelengths traverse the transforms again in the adjoint, giving
    eight pupil-width sums at the peak gradient.
    """
    config, inputs, probe = _config(), _inputs(), _probe()
    offset = _seam_point()
    model, source = nircam_band_model(config, inputs, _band())

    def run(checkpoint):
        tuned = dataclasses.replace(model, checkpoint=checkpoint)

        def loss(offset, position):
            src = eqx.tree_at(lambda s: s.position_arcsec, source, position)
            return jnp.sum(probe * _with_seam(tuned, offset).image((src,)).data)

        point = (offset, source.position_arcsec)
        return loss(*point), jax.grad(loss, argnums=(0, 1))(*point)

    value_on, grads_on = run(True)
    value_off, grads_off = run(False)
    np.testing.assert_allclose(
        value_on, value_off, rtol=2 * NPUP * eps(value_on.dtype), atol=0
    )
    for g_on, g_off in zip(grads_on, grads_off, strict=True):
        scale = jnp.max(jnp.abs(g_off))
        assert scale > 0.0
        np.testing.assert_allclose(
            g_on, g_off, rtol=0, atol=float(ulps(8 * NPUP, scale))
        )


def test_detector_plus_y_lands_on_plus_rows():
    """No mask, no OPD: a y-asymmetric pupil image displaced by m output
    samples toward +y moves m rows toward +row.

    Use one rounding per pupil sample in each of the two Fourier sums.
    Their peak sets the absolute scale for cancellation in faint samples.
    """
    m = 3
    config = _config(focal_mask=False, lyot_stop=False, si_wfe=False)
    model, _ = nircam_band_model(config, _inputs(), _band(cube=None))
    pitch = SCALE / OVERSAMPLE

    def at(detector_offset):
        return PointSource(jnp.asarray(detector_offset))

    on_axis = np.asarray(model.image((at([0.0, 0.0]),)).data)
    shifted = np.asarray(model.image((at([0.0, m * pitch]),)).data)
    np.testing.assert_allclose(
        shifted[m:], on_axis[:-m], rtol=0, atol=float(ulps(2 * NPUP, on_axis.max()))
    )
    assert isinstance(model, PolychromaticPath)
