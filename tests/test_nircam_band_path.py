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
import optixstuff as ox
import pytest
import scipy.signal
import scipy.special
from hwoutils.constants import two_pi
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import canonical
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from physicaloptix.core import ChromaticTable
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    BandLimitedRoundMask,
    FocalPlaneMask,
    MaskModes,
    ParametricFocalMask,
    mask_basis,
)
from physicaloptix.elements import base as base_module
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource, integrate_detector_pixels
from physicaloptix.transforms import WindowedFraunhofer
from scipy.interpolate import BSpline
from test_band_oracle import nircam_band_image

from instrumentarium import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    NIRCamPixelResponse,
    build_nircam,
    build_nircam_band,
    nircam_detector_rates,
)
from instrumentarium import nircam as nircam_module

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

    @pytest.mark.parametrize("name", ["ote_opd", "lyot_stp"])
    def test_free_stages_rejects_unsupported_names(self, name):
        """Fails if a stage other than the focal mask or Lyot stop can be free.

        Args:
            name: An existing unsupported stage name or a misspelling.
        """
        with pytest.raises(
            ValueError, match=rf"free_stages.*{name}.*allowed.*focal_mask.*lyot_stop"
        ):
            _config(free_stages=(name,))

    def test_free_stages_rejects_repeated_names(self):
        """Fails if a stage can be declared free twice."""
        with pytest.raises(ValueError, match=r"free_stages.*repeated.*lyot_stop"):
            _config(free_stages=("lyot_stop", "lyot_stop"))

    @pytest.mark.parametrize("name", ["lyot_stop", "focal_mask"])
    def test_free_stages_refuses_a_stage_that_is_off(self, name):
        """Fails if a free stage is accepted when explicitly switched off.

        Args:
            name: The stage whose toggle is being checked.
        """
        # The builder resolves "auto" from the presence of the stage input.
        assert _config(free_stages=(name,), **{name: "auto"}).free_stages == (name,)
        with pytest.raises(ValueError, match="free_stages"):
            _config(free_stages=(name,), **{name: False})

    @pytest.mark.parametrize(
        ("name", "absent"),
        [("lyot_stop", "lyot_amplitude"), ("focal_mask", "focal_mask")],
    )
    def test_a_free_stage_needs_a_stage_that_resolves_to_present(self, name, absent):
        """Fails if the band plans a free stage that "auto" resolved to absent.

        Args:
            name: The free stage.
            absent: The input field removed so that the stage resolves to absent.
        """
        inputs = dataclasses.replace(_inputs(), **{absent: None})
        config = _config(free_stages=(name,), **{name: "auto"})
        with pytest.raises(ValueError, match=rf"free_stages.*{name}.*absent"):
            build_nircam_band(config, inputs, _band())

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


def _mask_axis_arcsec(mask, wavelength_nm):
    return lambda_d_to_arcsec(
        grid_axis(mask.transform.grid_out), wavelength_nm, DIAMETER_M
    )


@pytest.fixture(scope="module")
def mask_band():
    """Three nodes with a mode box half the width of the first mask window."""
    first, last = _si_cube()
    band = _band(
        nodes=(3000.0, 3300.0, 3600.0),
        weights=(2.0, 1.0, 3.0),
        cube=np.stack((first, (first + last) / 2, last)),
    )
    inputs = _inputs()
    config = _config(planned=False)
    plain, _ = build_nircam_band(config, inputs, band)
    axis = _mask_axis_arcsec(
        plain.path.stage("focal_mask").ops[0], band.wavelengths_nm[0]
    )
    modes = MaskModes(
        half_width_arcsec=float(np.ptp(axis) / 4), radial=8, tensor_per_axis=10
    )
    return config, inputs, band, modes


def _mask_amplitude(model):
    return model.path.stage("focal_mask").amplitude


def _mask_opd(model):
    return model.path.stage("focal_mask").opd_nm


def _draw_mask_coefficients(mask):
    rng = np.random.default_rng(0)
    amplitude = jnp.asarray(
        0.05 * rng.normal(size=mask.amplitude.shape), dtype=mask.amplitude.dtype
    )
    opd_nm = (
        jnp.asarray(20.0 * rng.normal(size=mask.opd_nm.shape), dtype=mask.opd_nm.dtype)
        if mask.opd_nm is not None
        else None
    )
    return amplitude, opd_nm


def _render_mask_image(model, source, amplitude, opd_nm):
    model = eqx.tree_at(_mask_amplitude, model, amplitude)
    if opd_nm is not None:
        model = eqx.tree_at(_mask_opd, model, opd_nm)
    return model.image((source,)).data


def _mask_node_field(model, source, wavelength_nm):
    return source.entrance_field(
        model.entrance, wavelength_nm, model.pupil_diameter_m, model.source_parity
    )


def test_mask_modes_none_keeps_the_design_table():
    """Fails if the default band wraps the design table in a parametric mask."""
    config, inputs, band = _config(), _inputs(), _band()
    implicit, source = build_nircam_band(config, inputs, band)
    design = implicit.path.stage("focal_mask")
    assert isinstance(design, ChromaticTable)
    assert all(isinstance(op, FocalPlaneMask) for op in design.ops)

    explicit, explicit_source = build_nircam_band(
        dataclasses.replace(config, mask_modes=None), inputs, band
    )
    assert tuple(stage.name for stage in implicit.path.stages) == tuple(
        stage.name for stage in explicit.path.stages
    )
    assert jax.tree.structure(implicit) == jax.tree.structure(explicit)
    np.testing.assert_array_equal(
        implicit.image((source,)).data, explicit.image((explicit_source,)).data
    )


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("opd", [False, True])
def test_mask_modes_zero_coefficients_equal_design_image(mask_band, planned, opd):
    """Fails if zero amplitude or OPD changes the image by more than 8 peak ULPs."""
    config, inputs, band, modes = mask_band
    config = dataclasses.replace(config, planned=planned)
    plain, source = build_nircam_band(config, inputs, band)
    model, _ = build_nircam_band(
        dataclasses.replace(config, mask_modes=dataclasses.replace(modes, opd=opd)),
        inputs,
        band,
    )
    mask = model.path.stage("focal_mask")
    assert isinstance(mask, ParametricFocalMask)
    dtype = mask.design.ops[0].transmission.dtype
    assert mask.basis.radial.dtype == mask.basis.tensor_x.dtype == dtype
    assert mask.amplitude.dtype == dtype
    assert not np.any(mask.amplitude)
    assert (mask.opd_nm is not None) == opd
    if opd:
        assert mask.opd_nm.dtype == dtype
        assert not np.any(mask.opd_nm)
    want = plain.image((source,)).data
    np.testing.assert_allclose(
        model.image((source,)).data, want, rtol=0, atol=float(ulps(8, want.max()))
    )


@pytest.mark.float64_only(reason="The original band must be built with x64 enabled.")
@pytest.mark.parametrize("opd", [False, True])
def test_mask_modes_bound_transmission_uses_converted_precision(mask_band, opd):
    """Fails if static float64 basis samples promote float32 bound transmissions."""
    config, inputs, band, modes = mask_band
    model, _ = build_nircam_band(
        dataclasses.replace(config, mask_modes=dataclasses.replace(modes, opd=opd)),
        inputs,
        band,
    )
    mask = model.path.stage("focal_mask")
    original_dtype = np.complex128 if opd else np.float64
    assert (
        mask.at_wavelength(band.wavelengths_nm[0]).transmission.dtype == original_dtype
    )
    narrowed = canonical(model, precision="float32").path.stage("focal_mask")
    expected_dtype = np.complex64 if opd else np.float32
    for wavelength_nm in band.wavelengths_nm:
        assert (
            narrowed.at_wavelength(wavelength_nm).transmission.dtype == expected_dtype
        )


def test_mask_modes_sample_each_node_on_its_angular_axis(mask_band):
    """Fails if any later wavelength reuses the first node's angular sampling."""
    config, inputs, band, modes = mask_band
    model, _ = build_nircam_band(
        dataclasses.replace(config, mask_modes=modes), inputs, band
    )
    mask = model.path.stage("focal_mask")
    nt = modes.tensor_per_axis
    kx, ky = 2, nt // 2
    knots = np.linspace(-modes.half_width_arcsec, modes.half_width_arcsec, nt + 4)
    spline_x = BSpline.basis_element(knots[kx : kx + 5], extrapolate=False)
    spline_y = BSpline.basis_element(knots[ky : ky + 5], extrapolate=False)
    coefficients = mask.amplitude.at[modes.radial + ky * nt + kx].set(1)
    for node, (op, wavelength_nm) in enumerate(
        zip(mask.design.ops, band.wavelengths_nm, strict=True)
    ):
        axis = _mask_axis_arcsec(op, wavelength_nm)
        x = np.nan_to_num(spline_x(axis), nan=0.0)
        y = np.nan_to_num(spline_y(axis), nan=0.0)
        expected = np.outer(y, x) / (2 / 3) ** 2  # Normalize each cubic to unit peak.
        assert np.ptp(expected) > 0
        got = mask.basis.map(coefficients, node)
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=float(ulps(16, coefficients.max()))
        )


def test_mask_modes_opd_changes_bound_complex_transmission(mask_band):
    """Fails if OPD is disconnected, negated, or omitted when binding a node."""
    config, inputs, band, modes = mask_band
    modes = dataclasses.replace(modes, opd=True)
    model, _ = build_nircam_band(
        dataclasses.replace(config, mask_modes=modes), inputs, band
    )
    _, opd_nm = _draw_mask_coefficients(model.path.stage("focal_mask"))
    model = eqx.tree_at(_mask_opd, model, opd_nm)
    mask = model.path.stage("focal_mask")
    node = 1
    wavelength_nm = band.wavelengths_nm[node]
    basis = mask.basis
    radial_opd = np.einsum("r,ryx->yx", opd_nm[: modes.radial], basis.radial[node])
    tensor_opd = np.einsum(
        "ij,iy,jx->yx",
        opd_nm[modes.radial :].reshape(modes.tensor_per_axis, modes.tensor_per_axis),
        basis.tensor_y[node],
        basis.tensor_x[node],
    )
    design = np.asarray(mask.design.ops[node].transmission)
    expected = design * np.exp(1j * two_pi * (radial_opd + tensor_opd) / wavelength_nm)
    assert np.max(np.abs(expected.imag)) > 0
    bound = model.path.at_wavelength(wavelength_nm).stage("focal_mask")
    atol = float(ulps(16, design.max()))
    np.testing.assert_allclose(mask.transmission(node), expected, rtol=0, atol=atol)
    np.testing.assert_allclose(bound.transmission, expected, rtol=0, atol=atol)


@pytest.mark.float64_only(
    reason="The relative field residual is resolved below float32."
)
def test_mask_modes_science_field_is_affine_in_amplitude(mask_band):
    """Fails if the science field responds nonlinearly to amplitude at either scale."""
    config, inputs, band, modes = mask_band
    modes = dataclasses.replace(modes, radial=4, tensor_per_axis=3)
    model, source = build_nircam_band(
        dataclasses.replace(config, mask_modes=modes), inputs, band
    )
    mask = model.path.stage("focal_mask")
    amplitude, _ = _draw_mask_coefficients(mask)
    wavelength_nm = band.wavelengths_nm[1]
    entrance = _mask_node_field(model, source, wavelength_nm)

    def science_field(coeffs):
        updated = eqx.tree_at(_mask_amplitude, model, coeffs)
        path = updated.path.at_wavelength(wavelength_nm)
        field, _ = path.propagate(entrance)
        return field.data

    one_hot = jnp.eye(amplitude.size, dtype=amplitude.dtype)
    trials = jnp.vstack((jnp.zeros_like(amplitude), one_hot, amplitude, 10 * amplitude))
    fields = jax.vmap(science_field)(trials)
    responses = (fields[1:] - fields[0]).reshape(amplitude.size + 2, -1)
    for scale, response in zip((1, 10), responses[-2:], strict=True):
        expected = (scale * amplitude) @ responses[:-2]
        assert jnp.linalg.norm(expected) > 0
        residual = jnp.linalg.norm(response - expected) / jnp.linalg.norm(expected)
        assert residual <= 1e-12  # tol: exact-algebra, normalized field residual


@pytest.mark.parametrize("opd", [False, True])
def test_mask_modes_planned_image_equals_unplanned(mask_band, opd):
    """Fails if planning drops perturbed rows, skips pruning, or keeps all rows."""
    config, inputs, band, modes = mask_band
    config = dataclasses.replace(config, mask_modes=dataclasses.replace(modes, opd=opd))
    plain, source = build_nircam_band(config, inputs, band)
    planned, _ = build_nircam_band(
        dataclasses.replace(config, planned=True), inputs, band
    )
    mask = planned.path.stage("focal_mask")
    for op in mask.design.ops:
        assert op.row_plan is not None
        assert 0 < op.row_plan.size < op.transmission.shape[0]
    amplitude, opd_nm = _draw_mask_coefficients(mask)
    want = _render_mask_image(plain, source, amplitude, opd_nm)
    got = _render_mask_image(planned, source, amplitude, opd_nm)
    np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(16, want.max())))


def test_mask_modes_allow_free_focal_mask(mask_band):
    """Fails if freeing the focal mask is rejected or retains any row plan."""
    config, inputs, band, modes = mask_band
    config = dataclasses.replace(
        config, planned=True, mask_modes=modes, free_stages=("focal_mask",)
    )
    model, _ = build_nircam_band(config, inputs, band)
    assert all(op.row_plan is None for op in model.path.stage("focal_mask").design.ops)


@pytest.fixture(scope="module")
def companion(mask_band):
    """A one-node band with a point source at 0.8 of the box half width."""
    _, inputs, band, modes = mask_band
    wavelength_nm = band.wavelengths_nm[0]
    band = _band(nodes=(wavelength_nm,), weights=(1.0,), cube=None)
    source_x_arcsec = 0.08
    center_arcsec = (source_x_arcsec - 0.8 * modes.half_width_arcsec, 0.0)
    design = dataclasses.replace(inputs.focal_mask, center_arcsec=center_arcsec)
    inputs = dataclasses.replace(inputs, focal_mask=design)
    config = _config(
        planned=False,
        ote_opd=False,
        si_wfe=False,
        source_position_arcsec=(source_x_arcsec, 0.0),
        mask_modes=modes,
    )
    model, source = build_nircam_band(config, inputs, band)
    design_op = model.path.stage("focal_mask").design.ops[0]
    axis_arcsec = _mask_axis_arcsec(design_op, wavelength_nm)
    kx = modes.tensor_per_axis - 1
    ky = modes.tensor_per_axis // 2
    row = modes.radial + ky * modes.tensor_per_axis
    amplitude = (
        model.path.stage("focal_mask")
        .amplitude.at[row + kx]
        .set(0.05 * np.random.default_rng(1).normal())
    )
    entrance = _mask_node_field(model, source, wavelength_nm)
    _, taps = model.path.at_wavelength(wavelength_nm).propagate(
        entrance, taps=("inversion",)
    )
    pre_mask = design_op.transform.forward(taps["inversion"])
    return {
        "model": model,
        "source": source,
        "modes": modes,
        "wavelength_nm": wavelength_nm,
        "center_arcsec": center_arcsec,
        "axis_arcsec": axis_arcsec,
        "design_op": design_op,
        "amplitude": amplitude,
        "entrance": entrance,
        "pupil_energy": float(jnp.sum(jnp.abs(taps["inversion"].data) ** 2)),
        "weights": np.asarray(pre_mask.intensity().data),
        "transposed": modes.radial + kx * modes.tensor_per_axis + ky,
    }


def _companion_gain(companion, amplitude, center_arcsec=None):
    modes = companion["modes"]
    basis = mask_basis(
        modes,
        (companion["axis_arcsec"],),
        (companion["wavelength_nm"],),
        center_arcsec=center_arcsec or companion["center_arcsec"],
        dtype=companion["design_op"].transmission.dtype,
    )
    return np.asarray(basis.map(amplitude, 0))


def _mask_output_energy(companion, model):
    """Energy of the field leaving the mask stage, on the pupil array."""
    path = model.path.at_wavelength(companion["wavelength_nm"])
    _, taps = path.propagate(companion["entrance"], taps=("focal_mask",))
    return float(jnp.sum(jnp.abs(taps["focal_mask"].data) ** 2))


def _energy_law(companion):
    """The PSF-weighted energy law and its a-priori tolerance.

    Returns:
        The reference change, its tolerance, the observed change function of a
        model, and the unmodulated energy.
    """
    model, design_op = companion["model"], companion["design_op"]
    weights = companion["weights"] * np.asarray(design_op.transmission) ** 2
    gain = _companion_gain(companion, companion["amplitude"])
    reference = float(np.average((1 + gain) ** 2 - 1, weights=weights))
    # Parseval on the padded plane: the field after the mask carries
    # c sum(I m0^2 (1 + a)^2), with c fixed by the unmasked field.
    scale = companion["pupil_energy"] / float(companion["weights"].sum())
    baseline = _mask_output_energy(companion, model)
    design_leak = scale * float(weights.sum()) - baseline
    perturbation = scale * float((weights * gain**2).sum())
    # Out-of-array energy is that of u + v, u from the design mask and v from
    # the modulation, with |v|^2 at most the perturbation energy.
    leak_change = 2 * np.sqrt(abs(design_leak) * perturbation) + perturbation
    tolerance = (abs(reference) * abs(design_leak) + leak_change) / baseline + float(
        ulps(256, jnp.ones((), design_op.transmission.dtype))
    )
    return reference, tolerance, baseline


def test_mask_modes_companion_energy_follows_the_weighted_gain_law(companion):
    """Fails if the tensor gain acts on the wrong node, sign or position.

    A point source at ``theta_p`` illuminates the mask with the focal-plane
    intensity ``I``. The field after the mask is ``m0 (1 + a) F E``, and the
    padded-plane transform is unitary, so the energy leaving the mask changes
    by exactly ``sum(I m0^2 ((1 + a)^2 - 1)) / sum(I m0^2)``, the ``I m0^2``
    weighted mean of ``(1 + a)^2 - 1``. The pupil array crops the modulated
    field, so the energy seen on it differs by the change of the cropped
    energy. That energy is ``|u + v|^2`` with ``u`` the part from the design
    mask and ``v`` the part from ``a``, and ``|v|^2`` is at most
    ``c sum(I m0^2 a^2)``. The tolerance is therefore
    ``(|ref| L0 + 2 sqrt(L0 V) + V) / E0`` plus 256 ulp, with ``L0`` the
    design-mask leak and ``V`` that bound, both from the weights and the
    unmodulated output.

    The earlier form of this check compared the detector flux with
    ``(1 + <a>)^2 - 1`` at the ``I`` weighted mean ``<a>``. It disagreed by
    19.0 percent for this fixture and coefficient (the mean-of-a form with
    the ``I m0^2`` weights is 16.9 percent off the detector flux). The reference
    change, 1.0466e-2, matches the energy leaving the mask (1.0444e-2) to 0.2
    percent; the mean-of-a form differs from it by 0.17 percent, so it is the
    same law to second order in the spread of ``a``. The rest is downstream:
    the Lyot stop passes 69 percent of the energy and its throughput responds
    to the modulation (post-stop change 1.158e-2), and the small detector
    window adds another 0.07 percent of flux (1.223e-2). The detector flux is
    checked against a propagation with the modified transmission in the next
    test, not against an energy law.

    Mutants of the implementation (opposite sign, a transposed coefficient,
    the basis centred on the opposite side) change the energy by 1.0e-2 or
    more against a tolerance near 6e-4 and must fail it.
    """
    reference, tolerance, baseline = _energy_law(companion)
    model = companion["model"]

    def change(amplitude, center_arcsec=None):
        trial = eqx.tree_at(_mask_amplitude, model, amplitude)
        if center_arcsec is not None:
            basis = mask_basis(
                companion["modes"],
                (companion["axis_arcsec"],),
                (companion["wavelength_nm"],),
                center_arcsec=center_arcsec,
                dtype=companion["design_op"].transmission.dtype,
            )
            trial = eqx.tree_at(
                lambda m: m.path.stage("focal_mask").basis, trial, basis
            )
        return _mask_output_energy(companion, trial) / baseline - 1

    amplitude = companion["amplitude"]
    assert reference > 0
    assert abs(change(amplitude) - reference) <= tolerance
    transposed = (
        jnp.zeros_like(amplitude).at[companion["transposed"]].set(amplitude.max())
    )
    center = companion["center_arcsec"]
    for mutant in (
        change(-amplitude),
        change(transposed),
        change(amplitude, (-center[0], center[1])),
    ):
        assert abs(mutant - reference) > 10 * tolerance


def test_mask_modes_companion_flux_equals_the_modified_mask_propagation(companion):
    """Fails if the detector flux differs from a propagation through the plain mask.

    The detector flux after the Lyot stop and the detector window is not the
    energy law of the previous test, so its reference is a propagation with the
    design transmission multiplied by ``1 + a`` by hand and no parametric stage
    (exact algebra, 1e-10 relative in float64).
    """
    model, source = companion["model"], companion["source"]
    design_op = companion["design_op"]
    amplitude = companion["amplitude"]
    gain = _companion_gain(companion, amplitude)
    baseline_flux = float(model.image((source,)).data.sum())
    changed_flux = float(_render_mask_image(model, source, amplitude, None).sum())
    observed_change = changed_flux / baseline_flux - 1
    assert observed_change > 0
    if design_op.transmission.dtype == np.float64:
        plain_mask = FocalPlaneMask(
            design_op.transform, design_op.transmission * (1 + gain)
        )
        plain_model = eqx.tree_at(
            lambda m: m.path.stage("focal_mask"),
            model,
            ChromaticTable((plain_mask,), (companion["wavelength_nm"],)),
        )
        plain_change = (
            float(plain_model.image((source,)).data.sum()) / baseline_flux - 1
        )
        np.testing.assert_allclose(observed_change, plain_change, rtol=1e-10, atol=0)


def test_mask_modes_reject_complex_design_before_sampling_basis(monkeypatch):
    """Fails if a complex design reaches basis sampling or is accepted as real."""

    class ComplexMask(eqx.Module):
        design: BandLimitedRoundMask

        def transmission(self, x_arcsec, y_arcsec):
            return (1 + 1j) * self.design.transmission(x_arcsec, y_arcsec)

    def unexpected_basis(*args, **kwargs):
        pytest.fail("Tried to build a basis for a complex design transmission")

    monkeypatch.setattr(nircam_module, "mask_basis", unexpected_basis)
    inputs = _inputs()
    inputs = dataclasses.replace(inputs, focal_mask=ComplexMask(inputs.focal_mask))
    config = _config(mask_modes=MaskModes(half_width_arcsec=0.7))
    with pytest.raises(ValueError, match=r"mask_modes.*real design transmission"):
        build_nircam_band(config, inputs, _band())


def test_mask_modes_require_mask_modes_type():
    """Fails if a value of the wrong type survives configuration construction."""
    with pytest.raises(ValueError, match=r"mask_modes.*MaskModes"):
        _config(mask_modes="angular")


@pytest.mark.parametrize("toggle", [False, "auto"])
def test_mask_modes_require_present_focal_mask(toggle):
    """Fails if the band ignores modes when the focal mask resolves to absent."""
    inputs = _inputs()
    if toggle == "auto":
        inputs = dataclasses.replace(inputs, focal_mask=None)
    config = _config(focal_mask=toggle, mask_modes=MaskModes(half_width_arcsec=0.7))
    with pytest.raises(ValueError, match=r"mask_modes.*focal_mask"):
        build_nircam_band(config, inputs, _band())


@pytest.mark.parametrize(
    ("toggle", "diagnostic"),
    [
        (False, r"mask_modes.*focal_mask"),
        ("auto", r"mask_modes.*focal_mask"),
        (True, r"config\.focal_mask is set but the inputs carry no focal mask"),
    ],
)
def test_mask_modes_validate_focal_mask_before_missing_si_opd(toggle, diagnostic):
    """Fails if per-node SI validation hides the missing focal-mask diagnostic."""
    inputs = dataclasses.replace(_inputs(), focal_mask=None)
    config = _config(focal_mask=toggle, mask_modes=MaskModes(half_width_arcsec=0.7))
    with pytest.raises(ValueError, match=diagnostic):
        build_nircam_band(config, inputs, _band(cube=None))


def test_mask_modes_planned_amplitude_gradient_matches_unplanned(mask_band):
    """Fails if the planned image drops or corrupts the shared amplitude gradient."""
    config, inputs, band, modes = mask_band
    plain, source = build_nircam_band(
        dataclasses.replace(config, mask_modes=modes), inputs, band
    )
    planned = plain.plan()
    amplitude, _ = _draw_mask_coefficients(plain.path.stage("focal_mask"))
    weights = jnp.asarray(
        np.random.default_rng(1).normal(size=(DET_NPIX * OVERSAMPLE,) * 2),
        dtype=amplitude.dtype,
    )

    def scalar(coeffs, model):
        return jnp.sum(weights * _render_mask_image(model, source, coeffs, None))

    grad = jax.grad(scalar)
    want, got = grad(amplitude, plain), grad(amplitude, planned)
    peak = jnp.abs(want).max()
    assert peak > 0
    assert jnp.abs(got).max() > 0
    np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(16 * NPUP, peak)))


# NIRCam pixel response (public sources, see NIRCamPixelResponse.from_detector).
# JWST CRDS jwst_nircam_ipc_0028.fits (NRCALONG): deconvolution taps read from the
# file: centre 1.0273402929, edge -0.0065365410, corner -0.00029853315.
# Absolute anchor: the coupling kernel is the unit-sum crop of its inverse.
NRCALONG_COUPLING = {"centre": 0.973736, "edge": 6.20395e-3, "corner": 3.6198e-4}
# The in-flight kernel of the same detector in STPSF 2.2.0 (KERNEL_IPC_CUBE.fits)
# has edge taps of 5.972e-3: the ground kernel above sits within 10 percent.
STPSF_NRCALONG_EDGE = 5.972e-3
DETECTORS = (
    "NRCA1", "NRCA2", "NRCA3", "NRCA4", "NRCALONG",
    "NRCB1", "NRCB2", "NRCB3", "NRCB4", "NRCBLONG",
)  # fmt: skip


def test_nircam_coupling_kernel_matches_the_reference_file_values():
    """Fails if the CRDS taps are mis-transcribed, mis-inverted or not unit-sum.

    The record holds the unit-sum inverse of the file's deconvolution kernel; the
    literal taps are the inverse worked from the file values (rtol 1e-4, the
    float32 lane).
    """
    response = NIRCamPixelResponse.from_detector("NRCALONG")
    taps = np.asarray(response.ipc_kernel, dtype=float)
    want = NRCALONG_COUPLING
    np.testing.assert_allclose(taps[1, 1], want["centre"], rtol=1e-4)
    np.testing.assert_allclose(
        taps[[0, 1, 1, 2], [1, 0, 2, 1]], want["edge"], rtol=1e-4
    )
    np.testing.assert_allclose(
        taps[[0, 0, 2, 2], [0, 2, 0, 2]], want["corner"], rtol=1e-4
    )
    np.testing.assert_allclose(taps.sum(), 1.0, rtol=0, atol=1e-6)
    assert abs(taps[0, 1] - STPSF_NRCALONG_EDGE) < 0.1 * STPSF_NRCALONG_EDGE
    assert response.provenance["ipc_file"] == "jwst_nircam_ipc_0028.fits"


@pytest.mark.parametrize("detector", DETECTORS)
def test_nircam_coupling_kernel_inverts_the_recorded_deconvolution(detector):
    """Fails if a detector's record is not the inverse of its provenance taps.

    Coupling then deconvolving gives a delta to the charge the 3 by 3 crop dropped
    (recorded in the provenance) and the float32 rounding of the taps.
    """
    response = NIRCamPixelResponse.from_detector(detector)
    record = response.provenance
    centre = record["ipc_deconvolution_centre"]
    edge = record["ipc_deconvolution_edge"]
    corner = record["ipc_deconvolution_corner"]
    deconvolution = np.array(
        [[corner, edge, corner], [edge, centre, edge], [corner, edge, corner]]
    )
    taps = np.asarray(response.ipc_kernel, dtype=float)
    np.testing.assert_allclose(taps.sum(), 1.0, rtol=0, atol=1e-6)
    assert taps.min() > 0.0
    product = scipy.signal.convolve2d(taps, deconvolution)
    delta = np.zeros((5, 5))
    delta[2, 2] = 1.0
    bound = 3 * record["ipc_dropped_fraction"] + 1e-6
    assert np.abs(product - delta).max() < bound
    assert record["ipc_pedigree"] == "GROUND"


def test_nircam_response_refuses_an_unknown_detector():
    """Fails if a name outside the ten CRDS detectors builds a record."""
    with pytest.raises(ValueError, match="NRCA9"):
        NIRCamPixelResponse.from_detector("NRCA9")


def _selected(response):
    telescope = ox.Telescope(
        ox.SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=25.0)
    )
    detector = ox.Detector(
        pixel_scale_arcsec=SCALE,
        shape=(DET_NPIX, DET_NPIX),
        qe=0.9,
        pixel_response=response,
    )
    return ox.Observatory(
        telescope, (ox.Instrument("nircam", detector=detector),)
    ).select("nircam")


BANDPASS = ox.Band(3000.0, 3600.0)
RATE_E_PER_S = 1000.0
POST = ox.PostProcessing(0.1, 0.2, background_variance_factor=2.0)


def _framed(response, **extra):
    return nircam_detector_rates(
        _config(),
        _inputs(),
        _band(),
        _selected(response),
        electron_rate=RATE_E_PER_S,
        bandpass=BANDPASS,
        **extra,
    )


def test_installed_pixel_response_changes_the_framed_image_and_tags_it():
    """Fails if the render path skips the sub-pixel kernel or the coupling.

    Against the plain pixel sum, the coupling-only result is the zero-padded
    correlation with the record's taps, the diffusion-only result is the pixel
    integral with the record's sub-pixel kernel, and the full result differs
    from both; each carries the detector-frame tag. Tolerance: 1e-5 of the peak,
    above float32 round-off of a 9 by 9 sum.
    """
    plain = _framed(None)
    assert plain.frame == "detector"
    peak = float(np.abs(plain.planet).max())
    assert peak > 0.0
    atol = 1e-5 * peak

    coupled_only = NIRCamPixelResponse.from_detector("NRCALONG", diffusion=False)
    coupled = _framed(coupled_only)
    taps = np.asarray(coupled_only.ipc_kernel, dtype=float)
    want = scipy.signal.correlate2d(
        np.asarray(plain.planet[0], dtype=float), taps, "same"
    )
    assert coupled.frame == "detector"
    np.testing.assert_allclose(np.asarray(coupled.planet[0]), want, rtol=0, atol=atol)

    full = NIRCamPixelResponse.from_detector("NRCALONG")
    diffused_only = NIRCamPixelResponse(diffusion_sigma_px=full.diffusion_sigma_px)
    diffused = _framed(diffused_only)
    model, source = build_nircam_band(_config(), _inputs(), _band())
    kernel = full.subpixel_kernel(OVERSAMPLE)
    direct = integrate_detector_pixels(
        model.image((source,)), OVERSAMPLE, kernel=kernel
    )
    np.testing.assert_allclose(
        np.asarray(diffused.planet[0]),
        RATE_E_PER_S * np.asarray(direct.data),
        rtol=0,
        atol=atol,
    )
    assert (
        np.abs(np.asarray(diffused.planet) - np.asarray(plain.planet)).max()
        > 1e-3 * peak
    )

    both = _framed(full)
    assert both.frame == "detector"
    assert (
        np.abs(np.asarray(both.planet) - np.asarray(coupled.planet)).max() > 1e-3 * peak
    )
    assert (
        np.abs(np.asarray(both.planet) - np.asarray(diffused.planet)).max()
        > 1e-4 * peak
    )


@pytest.mark.parametrize("installed", [True, False])
def test_raw_electrons_are_refused_only_when_a_response_is_installed(installed):
    """Fails if the calculator scores raw electrons past an installed response.

    A raw record skips the response, so the calculator refuses it exactly when one
    is installed; the framed record of the same image is accepted.
    """
    response = NIRCamPixelResponse.from_detector("NRCALONG") if installed else None
    selected = _selected(response)
    framed = _framed(response)
    raw = ox.Rates((BANDPASS,), "electron", planet=framed.planet)
    assert raw.frame == "raw"
    if installed:
        with pytest.raises(ValueError, match="raw electron rates"):
            ox.snr(raw, selected, 3600.0, frame_time_s=100.0, post_processing=POST)
    else:
        assert np.isfinite(
            np.asarray(
                ox.snr(raw, selected, 3600.0, frame_time_s=100.0, post_processing=POST)
            )
        ).all()
    assert np.isfinite(
        np.asarray(
            ox.snr(framed, selected, 3600.0, frame_time_s=100.0, post_processing=POST)
        )
    ).all()


# Independent transcription of the ten CRDS reference files (context jwst_1584.pmap):
# detector -> (file, deconvolution centre, edge, corner), float32 values of the files.
CRDS_IPC = {
    "NRCA1": ("jwst_nircam_ipc_0026.fits", 1.0214220, -5.186454e-3, -1.690462e-4),
    "NRCA2": ("jwst_nircam_ipc_0025.fits", 1.0228941, -5.512069e-3, -2.114643e-4),
    "NRCA3": ("jwst_nircam_ipc_0030.fits", 1.0248964, -5.992231e-3, -2.318661e-4),
    "NRCA4": ("jwst_nircam_ipc_0021.fits", 1.0247453, -5.941003e-3, -2.453462e-4),
    "NRCALONG": ("jwst_nircam_ipc_0028.fits", 1.0273403, -6.536541e-3, -2.985332e-4),
    "NRCB1": ("jwst_nircam_ipc_0029.fits", 1.0224826, -5.417980e-3, -2.026838e-4),
    "NRCB2": ("jwst_nircam_ipc_0024.fits", 1.0204412, -4.935709e-3, -1.745930e-4),
    "NRCB3": ("jwst_nircam_ipc_0022.fits", 1.0239245, -5.763490e-3, -2.176294e-4),
    "NRCB4": ("jwst_nircam_ipc_0027.fits", 1.0249490, -6.006714e-3, -2.305109e-4),
    "NRCBLONG": ("jwst_nircam_ipc_0023.fits", 1.0248777, -5.936295e-3, -2.831265e-4),
}


@pytest.mark.parametrize("detector", DETECTORS)
def test_nircam_response_provenance_matches_the_reference_file(detector):
    """Fails if a detector is bound to another detector's file or taps."""
    file, centre, edge, corner = CRDS_IPC[detector]
    record = NIRCamPixelResponse.from_detector(detector).provenance
    assert record["ipc_file"] == file
    np.testing.assert_allclose(record["ipc_deconvolution_centre"], centre, rtol=1e-7)
    np.testing.assert_allclose(record["ipc_deconvolution_edge"], edge, rtol=1e-6)
    np.testing.assert_allclose(record["ipc_deconvolution_corner"], corner, rtol=1e-6)


def test_nircam_dropped_fraction_is_the_mass_outside_the_crop():
    """Fails if the recorded crop loss is not the mass of the inverse outside 3 by 3.

    NRCB4's file taps do not sum to one, so this separates the crop from the
    normalization of the inverse.
    """
    _, centre, edge, corner = CRDS_IPC["NRCB4"]
    kernel = np.zeros((64, 64))
    kernel[:3, :3] = [
        [corner, edge, corner],
        [edge, centre, edge],
        [corner, edge, corner],
    ]
    kernel = np.roll(kernel, (-1, -1), (0, 1))
    inverse = np.fft.fftshift(np.real(np.fft.ifft2(1 / np.fft.fft2(kernel))))
    crop = inverse[31:34, 31:34]
    want = (inverse.sum() - crop.sum()) / inverse.sum()
    got = NIRCamPixelResponse.from_detector("NRCB4").provenance["ipc_dropped_fraction"]
    np.testing.assert_allclose(got, want, rtol=1e-4)


@pytest.mark.parametrize(("channel", "detector", "arcsec", "scale"), [
    ("SW", "NRCA1", 0.0062, 0.031),
    ("LW", "NRCALONG", 0.018, 0.063),
])  # fmt: skip
def test_nircam_diffusion_width_is_the_stpsf_default_in_pixels(
    channel, detector, arcsec, scale
):
    """Fails if the diffusion width or its conversion to detector pixels changes."""
    response = NIRCamPixelResponse.from_detector(detector)
    np.testing.assert_allclose(
        float(response.diffusion_sigma_px), arcsec / scale, rtol=1e-6
    )
    assert response.provenance["diffusion_sigma_arcsec"] == arcsec
    assert response.provenance["diffusion_pixel_scale_arcsec"] == scale


def test_detector_rates_guards_geometry_and_forwards_conditions():
    """Fails if the render path frames a mismatched grid or drops the conditions."""
    selected = _selected(None)
    kwargs = {"electron_rate": RATE_E_PER_S, "bandpass": BANDPASS}
    for changes in ({"detector_npix": DET_NPIX - 2}, {"pixel_scale_arcsec": 2 * SCALE}):
        config = dataclasses.replace(_config(), **changes)
        with pytest.raises(ValueError, match="arcsec but the detector"):
            nircam_detector_rates(config, _inputs(), _band(), selected, **kwargs)
    with pytest.raises(NotImplementedError):
        nircam_detector_rates(
            _config(), _inputs(), _band(), selected, conditions=object(), **kwargs
        )


def test_detector_rates_shift_moves_content_down_and_right():
    """Fails if the registration shift has the documented sign reversed.

    A shift of one detector pixel in x moves the plain image one column right.
    """
    plain = np.asarray(_framed(None).planet[0])
    shifted = np.asarray(_framed(None, shift_px=(0.0, 1.0)).planet[0])
    atol = 1e-5 * np.abs(plain).max()
    np.testing.assert_allclose(shifted[:, 1:], plain[:, :-1], rtol=0, atol=atol)


def test_detector_rates_take_the_image_precision_for_a_wide_rate():
    """Fails if a float64 rate scalar widens float32 pixels before the frame."""
    wide = nircam_detector_rates(
        _config(),
        _inputs(),
        _band(),
        _selected(NIRCamPixelResponse.from_detector("NRCALONG")),
        electron_rate=np.float64(RATE_E_PER_S),
        bandpass=BANDPASS,
    )
    assert wide.planet.dtype == _framed(None).planet.dtype
    assert int(wide.status) == 0
