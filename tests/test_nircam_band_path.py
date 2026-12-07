"""``build_nircam_band``: the band as one late-bound path with shared seams.

Truth sources and tolerance bases:

- Identity with the per-node construction. With every seam at zero, the fold
  must reproduce ``nircam_band_image`` of ``test_band_oracle`` (the same stage
  arithmetic, one path per node) for a configuration with the focal mask,
  Lyot stop, an SI OPD cube and an off-axis source. The two summation orders
  agree to roundoff.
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
from physicaloptix.elements import BandLimitedRoundMask, FocalPlaneMask
from physicaloptix.elements import base as base_module
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import WindowedFraunhofer
from test_band_oracle import nircam_band_image

from instrumentarium import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    build_nircam,
    build_nircam_band,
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


class TestPlan:
    """Fails if the plan of the plain NIRCam band path changes the band image or its
    gradient beyond round-off, mis-plans a stage, or windows without a bound.

    The plain path is the definition: Babinet mask, per-call kernels, full-pupil
    science sum, shift interpolated per node and source. ``plan`` is compared with it.
    """

    def test_unplanned_build_has_no_planned_stage(self):
        """``planned=False`` makes only the definition; the rewrites are modes the plan
        sets on the stages.
        """
        model, _ = build_nircam_band(_config(planned=False), _inputs(), _band())
        for stage in model.path.stages:
            for op in getattr(stage.op, "ops", (stage.op,)):
                assert not isinstance(op, WindowedFraunhofer)
                assert getattr(op, "row_plan", None) is None

    def test_plan_equals_the_plain_path(self):
        """Image and OTE-offset gradient of the planned band equal the plain path's."""
        model, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        planned = model.plan(PlanDomain(2.0))
        assert all(
            isinstance(op, WindowedFraunhofer)
            for op in planned.path.stage("science_focal").ops
        )
        assert all(
            isinstance(op, FocalPlaneMask) and op.row_plan is not None
            for op in planned.path.stage("focal_mask").ops
        )
        _assert_image_and_gradient_equal(model, planned, source)

    def test_config_plans_the_band_with_its_shift_bound(self):
        """``planned`` (default) with ``lyot_max_shift_px`` equals planning by hand."""
        by_hand, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        built, _ = build_nircam_band(_config(lyot_max_shift_px=2.0), _inputs(), _band())
        assert built.path.stage("lyot_stop").shift_bound_px == 2.0
        _assert_image_and_gradient_equal(by_hand, built, source)

    def test_config_declares_the_stages_a_fit_will_free(self):
        """``free_stages`` passes through to the plan: a free mask keeps no row plan
        and a free stop no window box, and the image equals the unplanned one."""
        by_hand, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        built, _ = build_nircam_band(
            _config(lyot_max_shift_px=2.0, free_stages=("focal_mask", "lyot_stop")),
            _inputs(),
            _band(),
        )
        assert all(op.row_plan is None for op in built.path.stage("focal_mask").ops)
        assert built.path.stage("lyot_stop").box is None
        _assert_image_and_gradient_equal(by_hand, built, source)

    @pytest.mark.parametrize("shift", [(1.3, -0.8), (2.0, -2.0), (-1.7, 0.4)])
    def test_window_inside_the_bound_equals_the_full_sum(self, shift):
        """Image and gradient with the stop shifted within the plan's bound.

        Args:
            shift: Stop shift ``(x, y)`` in samples; both within the bound of 2.
        """
        model, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        shifted = _shifted(model, shift)
        _assert_image_and_gradient_equal(shifted, shifted.plan(PlanDomain(2.0)), source)

    def test_planned_mask_rows_are_the_exact_equality_count(self):
        """The plan prunes each node's mask to the rows that differ along x."""
        model, _ = build_nircam_band(_config(planned=False), _inputs(), _band())
        planned = model.plan()
        for plain, op in zip(
            model.path.stage("focal_mask").ops,
            planned.path.stage("focal_mask").ops,
            strict=True,
        ):
            values = np.asarray(plain.transmission)
            expected = np.flatnonzero(np.any(values != values[:, :1], axis=1))
            np.testing.assert_array_equal(np.asarray(op.row_plan), expected)
            assert 0 < len(expected) < values.shape[0]

    def test_window_is_the_stop_grown_by_the_bilinear_spread(self):
        """The science MFT window is the intersection of the pupil box and the Lyot stop
        box grown by ``ceil(bound)``, clipped to the grid."""
        inputs = _inputs()
        model, _ = build_nircam_band(_config(planned=False), inputs, _band())
        planned = model.plan(PlanDomain(1.2))

        def box(values, grow):
            rows, cols = (
                np.flatnonzero((np.asarray(values) != 0).any(axis=a)) for a in (1, 0)
            )
            return [
                (max(axis[0] - grow, 0), min(axis[-1] + 1 + grow, NPUP))
                for axis in (rows, cols)
            ]

        expected = tuple(
            (max(a0, b0), min(a1, b1))
            for (a0, a1), (b0, b1) in zip(
                box(inputs.pupil_amplitude, 0),
                box(inputs.lyot_amplitude, 2),
                strict=True,
            )
        )
        for science in planned.path.stage("science_focal").ops:
            assert science.window == expected
        unbounded = model.plan()
        assert all(
            op.window == ((0, NPUP), (0, NPUP))
            for op in unbounded.path.stage("science_focal").ops
        )

    def test_shift_beyond_the_bound_is_refused(self):
        """The bound is part of the plan: a larger concrete shift raises."""
        model, _ = build_nircam_band(_config(planned=False), _inputs(), _band())
        with pytest.raises(ValueError, match="shift_bound_px"):
            _shifted(model, (4.5, 0.0)).plan(PlanDomain(1.0))

    def test_planned_lyot_stop_is_interpolated_once(self, monkeypatch):
        """One planned image of two sources and two nodes interpolates the stop once."""
        model, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        calls = []
        real = base_module.shift_image

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(base_module, "shift_image", counting)
        other = PointSource(jnp.asarray([-0.2, 0.1]), flux=jnp.asarray(0.5))
        shifted = _shifted(model, (0.7, -0.3))
        planned = shifted.plan(PlanDomain(2.0))
        assert planned.path.stage("lyot_stop").box is not None
        jax.make_jaxpr(lambda m: m.image((source, other)).data)(planned)
        assert len(calls) == 1

    def test_a_built_band_can_be_replanned_with_its_stages_declared_free(self):
        """Following the guard's advice on the default planned model works: the second
        plan clears the row plans and the stop box that the first one set, so both
        transmissions differentiate to the unplanned gradient."""
        plain, source = build_nircam_band(_config(planned=False), _inputs(), _band())
        built, _ = build_nircam_band(_config(lyot_max_shift_px=2.0), _inputs(), _band())
        again = built.plan(PlanDomain(2.0, free=("focal_mask", "lyot_stop")))
        assert all(op.row_plan is None for op in again.path.stage("focal_mask").ops)
        assert again.path.stage("lyot_stop").box is None
        shape = plain.image((source,)).data.shape
        weight = jnp.asarray(np.random.default_rng(3).normal(size=shape))

        def grad(model):
            def loss(stop):
                moved = eqx.tree_at(
                    lambda m: m.path.stage("lyot_stop").transmission, model, stop
                )
                return jnp.sum(weight * moved.image((source,)).data)

            return jax.grad(loss)(plain.path.stage("lyot_stop").transmission + 0.1)

        want = grad(plain)
        np.testing.assert_allclose(
            grad(again),
            want,
            rtol=0,
            atol=float(ulps(16 * NPUP, jnp.abs(want).max())),
        )


class TestConfigValidation:
    """Fails if an option that cannot take effect is accepted."""

    def test_a_shift_bound_needs_a_lyot_stop_that_resolves_to_present(self):
        """``lyot_stop="auto"`` with inputs that carry no stop applies none, so a shift
        bound has nothing to bound and the builder refuses it."""
        no_stop = dataclasses.replace(_inputs(), lyot_amplitude=None)
        config = _config(lyot_stop="auto", lyot_max_shift_px=2.0)
        with pytest.raises(ValueError, match="lyot_max_shift_px"):
            build_nircam_band(config, no_stop, _band())
        build_nircam_band(
            dataclasses.replace(config, lyot_max_shift_px=None), no_stop, _band()
        )

    def test_free_stages_is_a_tuple_of_names_and_not_a_string(self):
        """A list becomes a tuple, and a bare string would split into characters."""
        assert _config(free_stages=["lyot_stop"]).free_stages == ("lyot_stop",)
        with pytest.raises(ValueError, match="not a string"):
            _config(free_stages="lyot_stop")

    @pytest.mark.parametrize(
        "option", [{"lyot_max_shift_px": 2.0}, {"free_stages": ("lyot_stop",)}]
    )
    def test_planning_options_need_planned(self, option):
        """``planned=False`` makes no plan, so a plan option has no effect and is
        refused.

        Args:
            option: A plan option set with ``planned=False``.
        """
        with pytest.raises(ValueError, match="planned"):
            _config(planned=False, **option)
