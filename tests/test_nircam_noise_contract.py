"""Detector head contract rows of the noise-law spec (N1) and its N5 limits.

N1 runs the head rows H1, H2, H3, H6, H10, H12, H17 and H21 on this class:

- H1: ``test_h1_documented_implementors``, ``test_h1_detector_contract``
- H2: ``test_nircam_noise_draws.py`` (moment grid)
- H3: ``test_h3_normalization``
- H6: ``test_nircam_noise_dense.py`` (N3, dense expected information)
- H10: ``test_h10_joint_mask_and_empty`` (and N5, the masked bright pixel)
- H12: ``test_h12_h21_walls_and_vmap_lanes`` (nonpositive and nonfinite variance)
- H17: ``test_h17_binding_refusals``
- H21: ``test_h12_h21_walls_and_vmap_lanes``

The optixstuff contract tests list their own detectors, so instrumentarium
repeats the checks through the shared public API for the one class it owns.
"""

import inspect
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.epoch import Epoch
from hwoutils.precision import PrecisionError
from hwoutils.provenance import build_stamps, stamp_tree
from optixstuff.testing import check_detector_contract, check_record_subclass

import instrumentarium

BANDS = (ox.Band(4200, 4600),)
PRODUCT = dict(product_level="cal", readout_pattern="RAPID", resampled=False)
CONVERSION = stamp_tree(("MJy/sr", np.array(2.0)))
RECORDED = PRODUCT | {"zero_point_conversion": CONVERSION}
FLOAT64 = pytest.mark.float64_only(reason="bound detector likelihoods require float64")


def _classes(base):
    for cls in base.__subclasses__():
        if (
            not inspect.isabstract(cls)
            and cls.__module__.split(".")[0] == "instrumentarium"
        ):
            yield cls
        yield from _classes(cls)


def make_detector(shape=(2, 3), **changes):
    (cls,) = _classes(ox.AbstractDetector)
    parameters = dict(
        variance_floor_e2_per_s2=0.75,
        variance_slope_e_per_s=0.5,
        row_rms_e_per_s=0.875,
        column_rms_e_per_s=0.625,
        readout_pattern=PRODUCT["readout_pattern"],
        product_level=PRODUCT["product_level"],
        built_at=build_stamps(zero_point_conversion=CONVERSION),
    )
    return cls(pixel_scale_arcsec=0.063, shape=shape, **(parameters | changes))


def rates(values, **kwargs):
    return ox.Rates(BANDS, "electron", planet=jnp.asarray(values), **kwargs)


def measurement(det, values, plan, *, facts=None, valid=None, **kwargs):
    image = ox.Image(
        jnp.asarray(values), det.grid, ("band",), ox.Measure.integral(), det.observable
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="NIRCam", bands=BANDS
    )
    return ox.ExposureData(
        image,
        exposure,
        valid=valid,
        built_at=build_stamps(**(RECORDED if facts is None else facts)),
        **kwargs,
    )


def test_h1_documented_implementors():
    classes = list(_classes(ox.AbstractDetector))
    assert len(classes) == 1
    (cls,) = classes
    assert cls.__module__ == "instrumentarium.nircam_noise"
    assert cls.__name__ not in instrumentarium.__all__
    assert getattr(instrumentarium.nircam_noise, cls.__name__) is cls
    assert (cls.observable, cls.law, cls.plan_type, cls.variance_sources) == (
        "electron/s",
        "exact",
        ox.RampPlan,
        ("model",),
    )
    assert (
        cls.pixels_independent,
        cls.aperture_reducible,
        cls.count_law,
        cls.has_information,
        cls.has_factor,
    ) == (False, False, False, True, False)


@FLOAT64
def test_h1_detector_contract():
    det = make_detector()
    plan = ox.RampPlan(1.0, 2, 3)
    data = measurement(
        det, np.ones((1, *det.shape)), plan, variance=np.full((1, *det.shape), 99.0)
    )
    obs = det.bind(data, plan)
    rate = rates(obs.observed)
    assert obs.observable == det.observable and obs.variance_source == "model"
    assert obs.variance is None and np.all(data.variance == 99)
    assert obs.valid.dtype == np.bool_ and obs.observed.dtype == np.float64
    for value in (
        *det.mean_and_variance(rate, plan),
        det.draw(jax.random.key(3900), rate, plan),
    ):
        assert value.shape == obs.observed.shape and np.all(np.isfinite(value))
    score, status = eqx.filter_jit(lambda d, o, r: (d.log_prob(o, r), d.status(o, r)))(
        det, obs, rate
    )
    assert score.shape == status.shape == ()
    assert score.dtype == np.float64 and np.isfinite(score)
    assert status.dtype == np.int32 and status == 0
    info = det.information(obs, rate)
    assert isinstance(info, ox.AbstractInformation)
    assert info.status == 0
    assert all(x.shape == obs.valid.shape for x in info.product(obs.observed))
    with pytest.raises(NotImplementedError):
        info.factor(obs.observed)
    with pytest.raises(NotImplementedError):
        det.pixel_log_prob(obs, rate)


@FLOAT64
def test_pixel_response_takes_the_detector_frame():
    """Fails if a score skips an installed pixel response, or the record is positional.

    With a pixel response, the shared contract runs on detector-frame rates and
    requires every score and the information to refuse raw electrons, naming
    ``detector_frame``; the whitener refuses them too. The information record
    adds its fields by keyword and inherits the status word.
    """
    identity = jnp.zeros((3, 3)).at[1, 1].set(1.0)
    det = make_detector(pixel_response=ox.PixelResponse(ipc_kernel=identity))
    plan = ox.RampPlan(1.0, 2, 3)
    obs = det.bind(measurement(det, np.ones((1, *det.shape)), plan), plan)
    framed = rates(obs.observed, frame="detector")
    check_detector_contract(det, obs, framed, key=jax.random.key(0))
    with pytest.raises(ValueError, match="detector_frame"):
        det.whiten(obs, obs.observed, rates(obs.observed))
    check_record_subclass(det.information(obs, framed), ox.AbstractInformation)


def test_model_variance_source():
    det = make_detector()
    plan = ox.RampPlan(1.0, 2, 1)
    rate = rates(jnp.ones((1, *det.shape)))
    with pytest.raises(ValueError, match="variance"):
        det.mean_and_variance(rate, plan, variance=1.0)
    with pytest.raises(ValueError, match="variance"):
        det.draw(jax.random.key(0), rate, plan, variance=1.0)


@FLOAT64
def test_h3_normalization(record_property):
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 3, 2)
    obs = det.bind(measurement(det, [[[2.0]]], plan), plan)
    rate = rates([[[1.0]]])
    mean, var = [x.item() for x in det.mean_and_variance(rate, plan)]
    density = jax.jit(
        jax.vmap(
            lambda y: jnp.exp(
                det.log_prob(replace(obs, observed=y.reshape(1, 1, 1)), rate)
            )
        )
    )
    errors = []
    for n in (1025, 2049):
        grid = np.linspace(mean - 12 * np.sqrt(var), mean + 12 * np.sqrt(var), n)
        errors.append(abs(np.trapezoid(density(grid), grid) - 1))
    assert max(errors) <= 1e-12
    record_property("normalization_error", max(errors))
    print("normalization error", max(errors))


@FLOAT64
def test_h10_joint_mask_and_empty():
    det = make_detector((1, 3))
    plan = ox.RampPlan(1.0, 2, 2)
    obs = det.bind(
        measurement(det, [[[2.0, np.nan, 3.0]]], plan, valid=[[[True, False, True]]]),
        plan,
    )
    assert obs.observed[0, 0, 1] == 0
    dirty = replace(obs, observed=obs.observed.at[0, 0, 1].set(jnp.nan))
    clean = jnp.array([[[0.25, 0.0, 1.5]]])
    masked = clean.at[0, 0, 1].set(jnp.nan)
    score = jax.jit(jax.value_and_grad(lambda x, o: det.log_prob(o, rates(x))))
    value, grad = score(masked, dirty)
    expected, expected_grad = score(clean, obs)
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(grad, expected_grad)
    assert grad[0, 0, 1] == 0
    empty = replace(dirty, valid=jnp.zeros_like(obs.valid))
    value, grad = score(masked, empty)
    assert value == 0
    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))
    for bright in (0.0, 1e12):
        rate = rates([[[-1e-3, bright, 1.5]]])
        assert det.status(obs, rate) == ox.INFEASIBLE_RATE
        assert det.log_prob(obs, rate) == -np.inf
    # N5: a masked bright pixel neither creates a wall nor moves the score.
    faint = rates([[[0.25, 0.0, 1.5]]])
    for bright in (1e12, 1e300):
        rate = rates([[[0.25, bright, 1.5]]])
        assert det.status(obs, rate) == 0
        np.testing.assert_array_equal(det.log_prob(obs, rate), det.log_prob(obs, faint))


@FLOAT64
def test_h12_h21_walls_and_vmap_lanes():
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)

    def lane(x, floor, upstream):
        d = eqx.tree_at(lambda t: t.variance_floor_e2_per_s2, det, floor)

        def score(v):
            r = rates(v.reshape(1, 1, 1), status=upstream)
            return d.log_prob(obs, r), d.status(obs, r)

        return jax.value_and_grad(score, has_aux=True)(x)

    (values, words), grads = jax.jit(jax.vmap(lane))(
        jnp.array([1.0, -1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0]),
        jnp.array([1.0, 1.0, 0.0, -1.0, 1.0, 1.0, np.inf, np.nan]),
        jnp.array([0, 0, 0, 0, 0, ox.OUT_OF_LINEAR_RANGE, 0, 0], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(
        words,
        [
            0,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
            0,
            ox.OUT_OF_LINEAR_RANGE,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
        ],
    )
    good = words == 0
    assert np.all(np.isfinite(values[good])) and np.all(np.isfinite(grads[good]))
    assert np.all(np.isneginf(values[~good])) and np.all(grads[~good] == 0)


@FLOAT64
def test_h17_binding_refusals():
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    data = measurement(det, [[[0.0]]], plan)
    with pytest.raises(ValueError, match="plan"):
        det.bind(data, ox.FramePlan(1.0, 2))
    with pytest.raises(ValueError, match="variance_source"):
        det.bind(data, plan, variance_source="delivered")
    with pytest.raises(ValueError, match="n_integrations"):
        det.bind(data, ox.RampPlan(1.0, 2, 0))
    with pytest.raises(ValueError, match="offset"):
        det.bind(data, plan, pedestal=1.0)
    with pytest.raises(ValueError, match="variance"):
        measurement(
            det,
            [[[0.0]]],
            plan,
            variance=replace(data.image, quantity="standard_deviation"),
        )
    with pytest.raises(ValueError, match="zero_point_conversion"):
        det.bind(measurement(det, [[[0.0]]], plan, facts=PRODUCT), plan)
    for field, value in (
        ("readout_pattern", "DEEP8"),
        ("product_level", "rate"),
        ("resampled", True),
    ):
        for facts in (
            PRODUCT | {field: value},
            {k: v for k, v in PRODUCT.items() if k != field},
        ):
            with pytest.raises(ValueError, match=field):
                det.bind(measurement(det, [[[0.0]]], plan, facts=facts), plan)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("variance_floor_e2_per_s2", 0.0),
        ("variance_floor_e2_per_s2", -1.0),
        ("variance_slope_e_per_s", -1.0),
        ("row_rms_e_per_s", np.nan),
        ("column_rms_e_per_s", -1.0),
        ("built_at", ()),
    ],
)
def test_calibration_fields(field, value):
    with pytest.raises(ValueError, match=field):
        make_detector(**{field: value})


@pytest.mark.float32_only(reason="checks the binding precision guard")
def test_binding_precision():
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    with pytest.raises(PrecisionError):
        det.bind(measurement(det, [[[0.0]]], plan), plan)


@FLOAT64
def test_calibration_conversion():
    """A new gain invalidates calibration even with the same optical provenance."""
    plan = ox.RampPlan(1.0, 2, 1)
    point = ox.ZeroPoint.build(
        band=BANDS[0],
        aperture=ox.ReferenceAperture(
            kind="infinite",
            radius_arcsec=None,
            annulus_arcsec=None,
            configuration="native",
        ),
        nodes_nm=jnp.array([4200.0, 4400.0, 4600.0]),
        weights_nm=jnp.array([1.0, 1.0, 1.0]),
        response=jnp.ones(3),
        reference_node_fractions=jnp.ones(3),
        pixel_solid_angle_sr=1.0e-13,
        photmjsr=4.0,
        gain=2.0,
    )
    det = make_detector(
        (1, 1), built_at=build_stamps(zero_point_conversion=point.conversion_digest())
    )
    native = measurement(det, [[[2.0]]], plan, facts=PRODUCT)
    delivered = ox.ExposureData(
        replace(native.image, quantity="MJy", measure=ox.Measure.density("sr")),
        native.exposure,
        built_at=native.built_at,
    )
    obs = det.bind(delivered, plan, zero_point=point)
    assert (
        dict(obs.built_at)["zero_point_conversion"]
        == dict(det.built_at)["zero_point_conversion"]
    )
    np.testing.assert_array_equal(obs.observed, [[[1.0]]])
    other = eqx.tree_at(
        lambda z: z.data_per_electron_rate, point, point.data_per_electron_rate * 2
    )
    for data in (native, delivered):
        with pytest.raises(ValueError, match="zero_point_conversion"):
            det.bind(data, plan, zero_point=other)
    converted_elsewhere = measurement(
        det,
        [[[2.0]]],
        plan,
        facts=PRODUCT | {"zero_point_conversion": other.conversion_digest()},
    )
    with pytest.raises(ValueError, match="zero_point_conversion"):
        det.bind(converted_elsewhere, plan, zero_point=point)


def _point(gain):
    return ox.ZeroPoint.build(
        band=BANDS[0],
        aperture=ox.ReferenceAperture(
            kind="infinite",
            radius_arcsec=None,
            annulus_arcsec=None,
            configuration="native",
        ),
        nodes_nm=jnp.array([4200.0, 4400.0, 4600.0]),
        weights_nm=jnp.array([1.0, 1.0, 1.0]),
        response=jnp.ones(3),
        reference_node_fractions=jnp.ones(3),
        pixel_solid_angle_sr=1.0e-13,
        photmjsr=4.0,
        gain=gain,
    )


@FLOAT64
def test_h17_bound_record_keeps_the_verified_conversion():
    """The bound exposure names its conversion, so a later gain change raises."""
    point, other = _point(2.0), _point(4.0)
    det = make_detector(
        (1, 1), built_at=build_stamps(zero_point_conversion=point.conversion_digest())
    )
    plan = ox.RampPlan(1.0, 2, 1)
    facts = PRODUCT | {"zero_point_conversion": point.conversion_digest()}
    obs = det.bind(
        measurement(det, [[[2.0]]], plan, facts=facts), plan, zero_point=point
    )
    assert "zero_point_conversion" in dict(obs.built_at)
    with pytest.raises(ValueError, match="zero_point_conversion"):
        obs.check_zero_point(other)


@FLOAT64
def test_h17_plan_and_band_agree_with_the_exposure():
    """A plan or a zero point that contradicts the exposure is refused."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    data = measurement(det, [[[1.0]]], plan)
    with pytest.raises(ValueError, match="plan"):
        det.bind(data, ox.RampPlan(1.0, 2, 20))
    point = _point(2.0)
    sky = ox.ExposureData(
        replace(data.image, quantity="MJy", measure=ox.Measure.density("sr")),
        replace(data.exposure, bands=(ox.Band(1000, 2000),)),
        built_at=data.built_at,
    )
    with pytest.raises(ValueError, match="band"):
        det.bind(sky, plan, zero_point=point)


@FLOAT64
def test_h12_traced_parameters_outside_their_domain_are_a_wall():
    """A fit that leaves a>0, b>=0 or rms>=0 under jit is walled, not scored."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)
    rate = rates([[[2.0]]])

    @jax.jit
    def word(floor, slope, row):
        d = eqx.tree_at(
            lambda t: (
                t.variance_floor_e2_per_s2,
                t.variance_slope_e_per_s,
                t.row_rms_e_per_s,
            ),
            det,
            (floor, slope, row),
        )
        return d.status(obs, rate)

    assert word(0.75, 0.5, 0.875) == 0
    for args in ((-1.0, 0.5, 0.875), (0.75, -0.5, 0.875), (0.75, 0.5, -1.0)):
        assert word(*args) == ox.INFEASIBLE_RATE


@FLOAT64
def test_h12_singular_capacitance_is_a_finite_gradient_wall():
    """A common mode that swamps the white floor is a wall with a zero gradient."""
    det = make_detector(
        (1, 1),
        variance_floor_e2_per_s2=2.0**-54,
        variance_slope_e_per_s=0.0,
        row_rms_e_per_s=1.0,
        column_rms_e_per_s=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)
    value, grad = jax.value_and_grad(lambda x: det.log_prob(obs, rates(x)))(
        jnp.ones((1, 1, 1))
    )
    assert value == -np.inf and np.all(grad == 0)
    assert det.status(obs, rates([[[1.0]]])) == ox.INFEASIBLE_RATE


@FLOAT64
def test_h12_singular_capacitance_has_finite_information():
    """Fails if a singular capacitance leaves information feasible or nonfinite."""
    det = make_detector(
        (1, 1),
        variance_floor_e2_per_s2=2.0**-54,
        variance_slope_e_per_s=0.0,
        row_rms_e_per_s=1.0,
        column_rms_e_per_s=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    unit = jnp.ones((1, 1, 1))
    obs = det.bind(measurement(det, unit, plan), plan)

    info = det.information(obs, rates(unit))
    assert info.status == ox.INFEASIBLE_RATE
    assert jnp.all(jnp.isfinite(info.inverse))
    assert all(jnp.all(jnp.isfinite(part)) for part in info.product(unit))


@FLOAT64
def test_whiten_gradient_is_finite_at_repeated_capacitance_eigenvalues():
    """Fails if repeated unit eigenvalues corrupt the whitened energy gradient."""
    det = make_detector((3, 4))
    plan = ox.RampPlan(1.0, 2, 1)
    base = jnp.arange(1.0, 13.0).reshape(1, *det.shape)
    residual = jnp.linspace(-2.0, 1.0, base.size).reshape(base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 0, :] = False
    valid[0, :, -1] = False
    obs = det.bind(measurement(det, base, plan, valid=valid), plan)

    whitened = det.whiten(obs, residual, rates(base))
    assert np.all(whitened[~valid] == 0)
    grad = jax.grad(lambda x: jnp.sum(det.whiten(obs, residual, rates(x)) ** 2))(base)
    assert np.all(np.isfinite(grad))
    assert np.all(grad[~valid] == 0)

    row, col = np.nonzero(valid[0])
    white, readout = det._noise(base[valid], plan)
    cov = (
        np.diag(white)
        + float(readout.row) ** 2 * (row[:, None] == row)
        + float(readout.column) ** 2 * (col[:, None] == col)
    )
    # For q = C^-1 r, the derivative of the energy is -q.T (dC) q.
    q = np.linalg.solve(cov, residual[valid])
    expected = -float(det.variance_slope_e_per_s) / plan.n_integrations.item() * q**2
    # tol: allow 32 condition-scaled float64 epsilons for the solves and reductions.
    tol = 32 * np.linalg.cond(cov) * np.finfo(float).eps
    np.testing.assert_allclose(grad[valid], expected, atol=tol, rtol=tol)


@FLOAT64
def test_whiten_singular_capacitance_is_a_zero_placeholder():
    """Fails if a rounded singular capacitance leaves a nonzero image or gradient."""
    det = make_detector(
        (1, 1),
        variance_floor_e2_per_s2=2.0**-55,
        variance_slope_e_per_s=2.0**-55,
        row_rms_e_per_s=1.0,
        column_rms_e_per_s=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    residual = jnp.ones((1, 1, 1), dtype=jnp.float64)
    x = jnp.ones_like(residual)
    obs = det.bind(measurement(det, x + residual, plan), plan)
    # One integration at unit rate gives white variance (2**-55 + 2**-55) / 1
    # = 2**-54. Both readout amplitudes are 1, so all capacitance entries round
    # to 2**54 in float64, including the diagonal entries 1 + 2**54.
    assert int(det.status(obs, rates(x))) & ox.INFEASIBLE_RATE
    whitened = det.whiten(obs, residual, rates(x))
    grad = jax.grad(lambda x: det.whiten(obs, residual, rates(x)).sum())(x)
    np.testing.assert_array_equal(whitened, np.zeros_like(residual))
    assert np.all(np.isfinite(grad))
    np.testing.assert_array_equal(grad, np.zeros_like(x))


@FLOAT64
def test_whiten_is_equivariant_under_transposition():
    """Fails if exchanging the row and column modes changes the whitened pixels."""
    det = make_detector((3, 4))
    transposed_det = make_detector(
        det.shape[::-1],
        row_rms_e_per_s=det.column_rms_e_per_s,
        column_rms_e_per_s=det.row_rms_e_per_s,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 2.0, size=(1, *det.shape))
    residual = rng.uniform(0.25, 1.5, size=base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 1, 2] = False
    obs = det.bind(measurement(det, base + residual, plan, valid=valid), plan)
    axes = (0, 2, 1)
    base_t, residual_t, valid_t = (x.transpose(axes) for x in (base, residual, valid))
    obs_t = transposed_det.bind(
        measurement(transposed_det, base_t + residual_t, plan, valid=valid_t), plan
    )

    whitened = det.whiten(obs, residual, rates(base))
    whitened_t = transposed_det.whiten(obs_t, residual_t, rates(base_t))
    # tol: allow 64 float64 epsilons for both evaluations with seven modes and
    # order-one inputs.
    tol = 64 * np.finfo(np.float64).eps
    np.testing.assert_allclose(whitened_t, whitened.transpose(axes), atol=tol, rtol=0)


@FLOAT64
def test_whiten_matches_the_symmetric_standardization():
    """Fails if whitening rotates the symmetrically standardized residual."""
    det = make_detector((3, 4))
    white_det = make_detector(det.shape, row_rms_e_per_s=0.0, column_rms_e_per_s=0.0)
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 2.0, size=(1, *det.shape))
    residual = rng.normal(size=base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 1, 2] = False
    obs = det.bind(measurement(det, base + residual, plan, valid=valid), plan)
    rate = rates(base)

    _, white_variance = white_det.mean_and_variance(rate, plan)
    inv_std = 1 / np.sqrt(np.asarray(white_variance)[valid])
    row, col = np.nonzero(valid[0])
    row_rms = float(det.row_rms_e_per_s)
    column_rms = float(det.column_rms_e_per_s)
    # C - D is the readout covariance. One integration leaves its RMS unscaled.
    readout_cov = row_rms**2 * (row[:, None] == row) + column_rms**2 * (
        col[:, None] == col
    )
    scaled_cov = np.eye(row.size) + inv_std[:, None] * readout_cov * inv_std
    eigenvalues, eigenvectors = np.linalg.eigh(scaled_cov)
    standardized = inv_std * residual[valid]
    expected = eigenvectors @ ((eigenvectors.T @ standardized) / np.sqrt(eigenvalues))

    # tol: allow 64 condition-scaled float64 epsilons for the small eigensolve
    # and matrix-vector products.
    tol = 64 * (eigenvalues[-1] / eigenvalues[0]) * np.finfo(np.float64).eps
    np.testing.assert_allclose(
        det.whiten(obs, residual, rate)[valid], expected, atol=tol, rtol=0
    )


@FLOAT64
@pytest.mark.parametrize("shape", [(3, 4), (6, 5)])
def test_whiten_is_finite_where_eigh_rounds_below_the_identity(shape):
    """Fails if a feasible capacitance near 1 / eps gives a NaN whitened image.

    The capacitance is the identity plus a Gram matrix, so its eigenvalues are at
    least 1. At a white variance of 2**-51 the gauge eigenvalue 1 sits below the
    rounding of ``eigh``, which returns it as zero or negative for some draws,
    while the Cholesky flag still reports a feasible rate.

    Args:
        shape: Detector shape.
    """
    det = make_detector(
        shape,
        variance_floor_e2_per_s2=2.0**-51,
        variance_slope_e_per_s=2.0**-51,
        row_rms_e_per_s=1.0,
        column_rms_e_per_s=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)

    def energy(x, obs, residual):
        return jnp.sum(det.whiten(obs, residual, rates(x)) ** 2)

    for seed in range(8):
        rng = np.random.default_rng(seed)
        base = jnp.asarray(rng.uniform(0.5, 2.0, size=(1, *shape)))
        residual = jnp.asarray(rng.normal(size=base.shape))
        obs = det.bind(measurement(det, base + residual, plan), plan)
        assert not int(det.status(obs, rates(base))) & ox.INFEASIBLE_RATE
        value, grad = jax.value_and_grad(energy)(base, obs, residual)
        assert np.isfinite(value), seed
        assert np.all(np.isfinite(grad)), seed


@FLOAT64
def test_whiten_jvp_matches_a_central_difference_per_pixel():
    """Fails if a whitened pixel's tangent disagrees with its finite difference."""
    det = make_detector((3, 4))
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(1)
    base = jnp.asarray(rng.uniform(0.5, 2.0, size=(1, *det.shape)))
    residual = jnp.asarray(rng.normal(size=base.shape))
    direction = jnp.asarray(rng.normal(size=base.shape))
    obs = det.bind(measurement(det, base + residual, plan), plan)

    def whitened(x):
        return det.whiten(obs, residual, rates(x))

    _, tangent = jax.jvp(whitened, (base,), (direction,))
    step = 1e-5
    central = (
        whitened(base + step * direction) - whitened(base - step * direction)
    ) / (2 * step)
    # tol: the central difference has O(step**2) truncation and O(eps / step)
    # rounding, both far below 1e-7 for this smooth, order-one map.
    np.testing.assert_allclose(tangent, central, rtol=0, atol=1e-7)


@FLOAT64
@pytest.mark.parametrize("gap", [1.5, 1e-9, 0.0])
def test_whitening_correction_jvp_matches_a_central_difference(gap):
    """Fails if the divided-difference JVP is wrong at distinct or close eigenvalues.

    Args:
        gap: Separation of the second and third capacitance eigenvalues.
    """
    rng = np.random.default_rng(2)
    basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    eigenvalues = np.array([1.0, 2.5, 2.5 + gap, 4.0, 7.0])
    cap = (basis * eigenvalues) @ basis.T
    cap = 0.5 * (cap + cap.T)
    noise = rng.normal(size=cap.shape)
    d_cap = 0.5 * (noise + noise.T)

    def reference(matrix):
        values, vectors = np.linalg.eigh(matrix)
        return (vectors / (values + np.sqrt(values))) @ vectors.T

    _, tangent = jax.jvp(
        instrumentarium.nircam_noise._whitening_correction,
        (jnp.asarray(cap),),
        (jnp.asarray(d_cap),),
    )
    step = 1e-5
    central = (reference(cap + step * d_cap) - reference(cap - step * d_cap)) / (
        2 * step
    )
    # tol: the matrix function is smooth even where eigenvalues meet, so the
    # central difference is accurate to O(step**2) plus O(eps / step).
    np.testing.assert_allclose(tangent, central, rtol=0, atol=1e-8)


@FLOAT64
def test_h1_components_sum_at_scoring_precision():
    """Moments and draws sum float32 components as the score does."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    big = jnp.full((1, 1, 1), 2.0**24, dtype=jnp.float32)
    one = jnp.ones_like(big)
    split = rates(big, star_leakage=one, thermal=-big)
    mean, _ = det.mean_and_variance(split, plan)
    assert mean.item() == 1.0
    key = jax.random.key(1)
    np.testing.assert_array_equal(
        det.draw(key, split, plan), det.draw(key, rates(one), plan)
    )


@FLOAT64
def test_h1_offset_reads_the_same_in_draw_and_score():
    """A vector offset is a band vector for draws, as it is for scoring."""
    det = make_detector((1, 2))
    plan = ox.RampPlan(1.0, 2, 1)
    rate = rates(jnp.ones((1, 1, 2)))
    with pytest.raises(ValueError, match="offset"):
        det.draw(jax.random.key(0), rate, plan, offset=jnp.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="offset"):
        det.mean_and_variance(rate, plan, offset=jnp.array([1.0, 2.0]))
