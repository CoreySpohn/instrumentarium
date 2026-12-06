"""``build_nircam_band``: the band as one late-bound path with shared seams.

Truth sources and tolerance bases:

- Identity with the per-node construction. With every seam at zero, the fold
  must reproduce ``nircam_band_image`` (the same stage arithmetic, one path
  per node) for a configuration with the focal mask, Lyot stop, an SI OPD
  cube and an off-axis source. The two summation orders agree to roundoff.
- Linearity of the node sum: the gradient of a shared leaf through the band
  equals the weight-summed gradients of the one-node bands (exact-algebra).
- Checkpoint on and off are one computation: equal values and gradients.
- The detector +y convention: a source offset toward +y by m output samples
  displaces the image by m rows toward +row (shift theorem of the continuous
  Fourier transform; a sign error moves it the other way).
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from physicaloptix.elements import BandLimitedRoundMask, SampledOptic
from physicaloptix.elements import base as base_module
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer, WindowedFraunhofer

from instrumentarium import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    build_nircam,
    build_nircam_band,
    nircam_band_image,
)

DIAMETER_M = 6.5
NPUP = 32
NODES_NM = (3000.0, 3600.0)
RAW_WEIGHTS = (2.0, 3.0)
SCALE = 0.0624
DET_NPIX = 9
OVERSAMPLE = 2
J1_ZERO2 = float(scipy.special.jn_zeros(1, 2)[1])
CORE_SIGMA = J1_ZERO2 / 0.6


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
        sigma_per_arcsec=CORE_SIGMA, regions=((0.1, 0.5, 0.2, None, 0.3),)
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
        "ote_opd": True,
        "focal_mask": True,
        "lyot_stop": True,
        "si_wfe": True,
        "mask_oversample": 2,
        "source_position_arcsec": (0.13, -0.07),
    }
    kwargs.update(extra)
    return NIRCamConfig(
        wavelength_nm=NODES_NM[0],
        pixel_scale_arcsec=SCALE,
        detector_npix=DET_NPIX,
        oversample=OVERSAMPLE,
        **kwargs,
    )


def _band(nodes=NODES_NM, weights=RAW_WEIGHTS, cube="default"):
    cube = _si_cube() if isinstance(cube, str) else cube
    return NIRCamBand(wavelengths_nm=nodes, weights=weights, si_opd_nm=cube)


def test_zero_seam_band_equals_nircam_band_image():
    """Use one rounding per pupil sample in each of the two Fourier sums.
    Their peak sets the absolute scale for cancellation in faint samples.
    """
    config, inputs, band = _config(), _inputs(), _band()
    reference = np.asarray(nircam_band_image(config, inputs, band).data)
    model, source = build_nircam_band(config, inputs, band)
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
def test_nircam_band_sums_independent_nodes_on_one_sky_grid(band_inputs):
    """Truth is the weighted sum of two independent NIRCam propagations.

    The node grids must coincide with the reported detector geometry
    (1e-9 relative in angle, exact shape and center). Doubling one camera pitch
    must prevent the sum.

    Use one rounding per pupil sample in each of the two Fourier sums.
    Their peak sets the absolute scale for cancellation in faint samples.

    Args:
        band_inputs: Synthetic or exported NIRCam pupil inputs.
    """
    config = _config(ote_opd=False, focal_mask=False, lyot_stop=False, si_wfe=False)
    model, source = build_nircam_band(config, band_inputs, _band(cube=None))
    image = model.image(source)
    expected = np.zeros(image.grid.shape)
    for wl, weight in zip(NODES_NM, RAW_WEIGHTS, strict=True):
        node_config = dataclasses.replace(config, wavelength_nm=wl)
        path, entrance = build_nircam(node_config, band_inputs)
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

    wide_path, _ = build_nircam(
        dataclasses.replace(node_config, pixel_scale_arcsec=2 * SCALE), band_inputs
    )
    unequal = eqx.tree_at(
        lambda m: m.path.stage("science_focal").ops[-1],
        model,
        wide_path.stage("science_focal"),
    )
    with pytest.raises(ValueError, match=r"3000.*3600"):
        unequal.image(source)


def test_stage_names_and_zero_seams():
    model, source = build_nircam_band(_config(), _inputs(), _band())
    assert [stage.name for stage in model.path.stages] == [
        "entrance_pupil",
        "ote_opd",
        "ote_offset",
        "inversion",
        "focal_mask",
        "lyot_stop",
        "si_wfe",
        "si_offset",
        "science_focal",
    ]
    assert model.source_parity == (1, -1)
    assert not np.any(np.asarray(model.path.stage("ote_offset").opd_nm))
    assert not np.any(np.asarray(model.path.stage("si_offset").opd_nm))
    assert not np.any(np.asarray(model.path.stage("lyot_stop").shift_px))
    np.testing.assert_array_equal(
        source.position_arcsec,
        np.asarray([0.13, -0.07], dtype=source.position_arcsec.dtype),
    )


def test_optional_stages_follow_the_config_toggles():
    config = _config(ote_opd=False, focal_mask=False, lyot_stop=False, si_wfe=False)
    model, _ = build_nircam_band(config, _inputs(), _band(cube=None))
    assert [stage.name for stage in model.path.stages] == [
        "entrance_pupil",
        "ote_offset",
        "inversion",
        "si_offset",
        "science_focal",
    ]


def _with_seams(model, offset, shift):
    model = eqx.tree_at(lambda m: m.path.stage("ote_offset").opd_nm, model, offset)
    return eqx.tree_at(lambda m: m.path.stage("lyot_stop").shift_px, model, shift)


def _seam_point():
    rng = np.random.default_rng(0)
    return jnp.asarray(5.0 * rng.standard_normal((NPUP, NPUP))), jnp.asarray(
        [0.3, -0.4]
    )


def test_seams_change_the_image():
    model, source = build_nircam_band(_config(), _inputs(), _band())
    base = np.asarray(model.image((source,)).data)
    offset, shift = _seam_point()
    moved = np.asarray(_with_seams(model, offset, shift).image((source,)).data)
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
    offset, shift = _seam_point()

    def grads(band):
        model, source = build_nircam_band(config, inputs, band)

        def loss(offset, shift):
            return jnp.sum(
                probe * _with_seams(model, offset, shift).image((source,)).data
            )

        return jax.grad(loss, argnums=(0, 1))(offset, shift)

    full = grads(_band())
    parts = [
        grads(_band(nodes=(wl,), weights=(1.0,), cube=cube[k : k + 1]))
        for k, wl in enumerate(NODES_NM)
    ]
    for i in range(2):
        summed = sum(w * part[i] for w, part in zip(weights, parts, strict=True))
        scale = jnp.max(jnp.abs(summed))
        assert scale > 0.0
        np.testing.assert_allclose(
            full[i], summed, rtol=0, atol=float(ulps(8 * NPUP, scale))
        )


def test_checkpoint_on_and_off_agree_in_value_and_gradient():
    """Allow two pupil-width sums for the primal row and column transforms.

    Both wavelengths traverse the transforms again in the adjoint, giving
    eight pupil-width sums at the peak gradient.
    """
    config, inputs, probe = _config(), _inputs(), _probe()
    offset, shift = _seam_point()
    model, source = build_nircam_band(config, inputs, _band())

    def run(checkpoint):
        tuned = dataclasses.replace(model, checkpoint=checkpoint)

        def loss(offset, shift, position):
            src = eqx.tree_at(lambda s: s.position_arcsec, source, position)
            return jnp.sum(probe * _with_seams(tuned, offset, shift).image((src,)).data)

        point = (offset, shift, source.position_arcsec)
        return loss(*point), jax.grad(loss, argnums=(0, 1, 2))(*point)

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
    config = _config(ote_opd=False, focal_mask=False, lyot_stop=False, si_wfe=False)
    model, _ = build_nircam_band(config, _inputs(), _band(cube=None))
    pitch = SCALE / OVERSAMPLE
    on_axis = np.asarray(model.image((PointSource([0.0, 0.0]),)).data)
    shifted = np.asarray(model.image((PointSource([0.0, m * pitch]),)).data)
    np.testing.assert_allclose(
        shifted[m:], on_axis[:-m], rtol=0, atol=float(ulps(2 * NPUP, on_axis.max()))
    )
    assert isinstance(model, PolychromaticPath)


def _shifted(model, shift):
    return eqx.tree_at(
        lambda m: m.path.stage("lyot_stop").shift_px, model, jnp.asarray(shift)
    )


def _render(source):
    def render(model, opd):
        model = eqx.tree_at(lambda m: m.path.stage("ote_offset").opd_nm, model, opd)
        return model.image((source,)).data

    return render


def _babinet_form(model):
    """The band model with every focal-mask row plan dropped (the Babinet form)."""
    ops = tuple(
        eqx.tree_at(lambda op: op.row_plan, op, None, is_leaf=lambda x: x is None)
        for op in model.path.stage("focal_mask").ops
    )
    return eqx.tree_at(lambda m: m.path.stage("focal_mask").ops, model, ops)


def _assert_image_and_gradient_equal(reference, fast, source):
    """Image and OTE-offset gradient of two models agree to round-off."""
    render = _render(source)
    opd = jnp.asarray(np.random.default_rng(0).normal(size=(NPUP, NPUP)) * 20.0)
    want, got = render(reference, opd), render(fast, opd)
    np.testing.assert_allclose(
        got, want, rtol=0, atol=float(ulps(8 * NPUP, jnp.abs(want).max()))
    )
    weight = jnp.asarray(np.random.default_rng(1).normal(size=want.shape))
    grads = [
        jax.grad(lambda o, m=model: jnp.sum(weight * render(m, o)))(opd)
        for model in (reference, fast)
    ]
    np.testing.assert_allclose(
        grads[1],
        grads[0],
        rtol=0,
        atol=float(ulps(16 * NPUP, jnp.abs(grads[0]).max())),
    )


class TestExactSpeed:
    """Fails if the row-pruned mask, the cached kernels or the Lyot-stop window
    change the band image or its gradient beyond round-off.

    The row-pruned mask transforms the constant rows by one scalar (compared with
    the Babinet form), the window drops only samples where the shifted Lyot stop is
    zero (compared with the unbounded full sum), and the cached kernel is the same
    matrix.
    """

    def test_pruned_mask_equals_the_babinet_form(self):
        """The default build, pruned, equals the Babinet form in image and gradient."""
        inputs, band = _inputs(), _band()
        model, source = build_nircam_band(_config(), inputs, band)
        _assert_image_and_gradient_equal(_babinet_form(model), model, source)

    def test_row_plan_counts_the_varying_rows_per_node(self):
        """The classification is the exact-equality count on each node's mask."""
        model, _ = build_nircam_band(_config(), _inputs(), _band())
        for op in model.path.stage("focal_mask").ops:
            values = np.asarray(op.transmission)
            expected = np.flatnonzero(np.any(values != values[:, :1], axis=1))
            np.testing.assert_array_equal(np.asarray(op.row_plan), expected)
            assert 0 < op.varying_rows() < values.shape[0]

    @pytest.mark.parametrize("shift", [(1.3, -0.8), (2.0, -2.0), (-1.7, 0.4)])
    def test_window_inside_the_bound_equals_the_full_sum(self, shift):
        """Image and gradient with the stop shifted within ``lyot_max_shift_px``.

        Args:
            shift: Stop shift ``(x, y)`` in samples; both within the bound of 2.
        """
        inputs, band = _inputs(), _band()
        full, source = build_nircam_band(_config(), inputs, band)
        boxed, _ = build_nircam_band(_config(lyot_max_shift_px=2.0), inputs, band)
        _assert_image_and_gradient_equal(
            _shifted(full, shift), _shifted(boxed, shift), source
        )

    def test_window_is_the_stop_grown_by_the_bilinear_spread(self):
        """The science transform is windowed to the stop grown by ``ceil(bound)``."""
        inputs = _inputs()
        model, _ = build_nircam_band(_config(lyot_max_shift_px=1.2), inputs, _band())
        stop = np.asarray(inputs.lyot_amplitude) != 0
        rows, cols = (np.flatnonzero(stop.any(axis=a)) for a in (1, 0))
        want = (
            (max(rows[0] - 2, 0), min(rows[-1] + 3, NPUP)),
            (max(cols[0] - 2, 0), min(cols[-1] + 3, NPUP)),
        )
        for science in model.path.stage("science_focal").ops:
            assert isinstance(science, WindowedFraunhofer)
            assert science.window == want
        unbounded, _ = build_nircam_band(_config(), inputs, _band())
        assert all(
            type(op) is Fraunhofer for op in unbounded.path.stage("science_focal").ops
        )

    def test_bound_needs_the_lyot_stop_and_is_non_negative(self):
        """The window is a Lyot-stop property."""
        with pytest.raises(ValueError, match="lyot_max_shift_px"):
            _config(lyot_stop=False, lyot_max_shift_px=2.0)
        with pytest.raises(ValueError, match="lyot_max_shift_px"):
            _config(lyot_max_shift_px=-1.0)

    def test_shift_beyond_the_bound_drops_content_silently(self):
        """The bound is part of the contract: a larger shift loses flux, no error."""
        inputs, band = _inputs(), _band()
        full, source = build_nircam_band(_config(), inputs, band)
        boxed, _ = build_nircam_band(_config(lyot_max_shift_px=1.0), inputs, band)
        shift = (4.5, 0.0)
        a = _shifted(full, shift).image((source,)).data
        b = _shifted(boxed, shift).image((source,)).data
        assert jnp.abs(a - b).max() > 1e-6 * jnp.abs(a).max()
        assert jnp.sum(b) < jnp.sum(a)

    def test_the_band_lyot_stop_is_a_bare_stage_and_interpolated_once(
        self, monkeypatch
    ):
        """The stop is a bare shifted ``SampledOptic`` (so it can be bound), and one
        image of two sources through two nodes interpolates it once.
        """
        model, source = build_nircam_band(_config(), _inputs(), _band())
        assert isinstance(model.path.stage("lyot_stop"), SampledOptic)
        calls = []
        real = base_module.shift_image

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(base_module, "shift_image", counting)
        other = PointSource(jnp.asarray([-0.2, 0.1]), flux=jnp.asarray(0.5))
        shifted = _shifted(model, (0.7, -0.3))
        jax.make_jaxpr(lambda m: m.image((source, other)).data)(shifted)
        assert len(calls) == 1
