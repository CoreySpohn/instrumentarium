"""Step compiler and the full-train interpreter on a small synthetic relay."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from jax.test_util import check_grads

from instrumentarium import roman_full
from instrumentarium.roman import dm_surface
from instrumentarium.roman_full import (
    POLARIZATION_PAIRS,
    RomanFull,
    compile_train,
    detector_image,
    polarization_maps,
    polarization_pair_maps,
    source_tilt,
    unpolarized_intensity,
)

LAM, N, D, DPIX = 550e-9, 64, 0.01, 32.0


def _steps():
    return [
        ("multiply", "tilt"),
        ("multiply", "pupil"),
        ("normalize",),
        ("lens", 0.5),
        ("propagate", 0.5, "focus", True),
        ("propagate", 0.25, "relay", False),
        ("lens", 0.25),
        ("propagate", 0.25, "pupil2", False),
        ("wavefront", "map"),
        ("propagate", 0.1, "pupil2", False),
    ]


def _arrays():
    x = (np.arange(N) - N // 2) / (DPIX / 2)
    pupil = (x[None, :] ** 2 + x[:, None] ** 2 <= 1.0).astype(float)
    return {
        "tilt": source_tilt(N, DPIX, 0.0, 0.0, LAM, LAM),
        "pupil": jnp.asarray(pupil),
        "map": jnp.zeros((N, N)),
    }


def _model():
    plan = compile_train(
        _steps(), lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX
    )
    model = RomanFull(
        arrays=_arrays(),
        program=plan.program,
        n=N,
        lam_m=LAM,
        pupil_diam_pix=DPIX,
        final_dx_m=plan.final.dx,
    )
    return plan, model


def test_compile_records_beams_and_unique_taps():
    plan, _ = _model()
    assert plan.taps == ("focus", "relay", "pupil2", "pupil2#2")
    assert len(plan.beams) == len(_steps())
    assert plan.beams[4].dx == plan.beams[0].dx


def test_odd_grid_rejected():
    """Fails if either entry point accepts an odd propagation grid."""
    with pytest.raises(ValueError, match="even"):
        compile_train([], lam_m=LAM, n=N - 1, beam_diameter_m=D, pupil_diam_pix=DPIX)
    with pytest.raises(ValueError, match="even"):
        RomanFull({}, (), N - 1, LAM, DPIX, D / DPIX)


def test_masks_on_matching_fft_grid():
    """Fails if the mask or field shifts by half a grid at an FFT boundary.

    With matching Fourier samples, each mask acts pointwise. Allow one row
    length per axis of each of the four matrix Fourier transforms.
    """
    n, diameter = 8, 4.0
    dx = D / diameter
    steps = [
        ("multiply", "field"),
        ("hlc_fpm", "hlc", "spot", dx),
        ("spc_fpm", "spc", dx, n),
    ]
    plan = compile_train(
        steps, lam_m=LAM, n=n, beam_diameter_m=D, pupil_diam_pix=diameter
    )
    y, x = np.indices((n, n))
    field = (x + 1j * y) / n
    spot = (x == 3) & (y == 5)
    hlc = np.where(spot, 0.2j, 0.8 + 0.1j)
    spc = np.where(x < y, 1.0, 0.5)
    arrays = {"field": field, "hlc": hlc, "spot": spot, "spc": spc}
    model = RomanFull(arrays, plan.program, n, LAM, diameter, dx)
    actual = eqx.filter_jit(lambda m: m()["end"])(model)
    np.testing.assert_allclose(
        actual, field * hlc * spc, rtol=0, atol=float(ulps(8 * n, np.abs(actual).max()))
    )


def test_run_conserves_energy_and_returns_taps():
    """Four FFTs across the relays each span two log2(N) axes before the final
    energy reduction.
    """
    _, model = _model()
    out = eqx.filter_jit(lambda m: m(taps=("focus", "pupil2")))(model)
    assert set(out) == {"focus", "pupil2", "end"}
    for k in out:
        assert float(jnp.sum(jnp.abs(out[k]) ** 2)) == pytest.approx(
            1.0, rel=8 * N.bit_length() * eps(out[k].dtype), abs=0
        )


def test_gradient_through_a_map():
    _, model = _model()

    def loss(opd):
        m = eqx.tree_at(lambda mm: mm.arrays["map"], model, opd)
        return jnp.sum(jnp.abs(m()["end"][:8, :8]) ** 2)

    g = jax.grad(loss)(model.arrays["map"])
    assert bool(jnp.all(jnp.isfinite(g)))


def test_unknown_step_rejected():
    with pytest.raises(ValueError, match="unknown step"):
        compile_train(
            [("bogus",)], lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX
        )


def test_end_field_is_finite_and_complex128():
    """Fails if propagation loses precision or yields a nonfinite field."""
    _, model = _model()
    end = model()["end"]
    assert end.dtype == jnp.complex128
    assert bool(jnp.all(jnp.isfinite(end)))


def test_detector_image_orientation_and_zoom():
    f = jnp.zeros((64, 64), complex).at[32, 40].set(1.0)
    img = detector_image(f, dx_m=1e-5, lam_m=LAM, defocus_c=0.0, output_dim=21, mag=1.0)
    ref = np.roll(np.rot90(np.fliplr(np.asarray(f)), 3), (1, 1), axis=(0, 1))
    ref = ref[32 - 10 : 32 + 11, 32 - 10 : 32 + 11]
    assert np.allclose(np.abs(np.asarray(img)), np.abs(ref), atol=1e-12)
    # Away from the focus the phase grows as pi c r^2 / lambda, beside a fixed -0.1.
    even = jnp.ones((64, 64), complex)
    img = detector_image(even, dx_m=1e-5, lam_m=LAM, defocus_c=2.0, output_dim=21)
    at = 1e-5 * (np.arange(21) - 10)
    phase = np.pi * 2.0 * np.add.outer(at**2, at**2) / LAM - 0.1
    np.testing.assert_allclose(img, np.exp(1j * phase), atol=1e-12)


def test_polarization_average_of_unit_piston_is_flat():
    zamp = np.zeros((2, 2, 6, 22))
    zamp[..., 0] = 1.0
    zpha = np.zeros((2, 2, 6, 22))
    amp, pha = polarization_maps(zamp, zpha, 575e-9, 309.0, 10)
    assert amp.shape == (340, 340)
    assert np.allclose(amp, 1.0)
    assert np.allclose(pha, 0.0)


def test_polarization_rejects_unsupported_condition():
    z = np.zeros((2, 2, 6, 22))
    with pytest.raises(ValueError, match="condition"):
        polarization_maps(z, z, 575e-9, 309.0, 5)


def test_build_helpers_are_public_on_roman_full():
    from instrumentarium import roman_full

    for name in (
        "PilotBeam",
        "plan_propagate",
        "plan_lens",
        "resample_map",
        "ellipse_mask",
        "noll_z6",
    ):
        assert name in roman_full.__all__
        assert callable(getattr(roman_full, name))


def test_dm_height_jacobian_matches_finite_differences():
    """A directional derivative through one actuator equals central differences."""
    inf_dx, pitch = 0.2e-3, 1e-3
    xi = (np.arange(21) - 10) * inf_dx
    influence = np.exp(-(xi[None, :] ** 2 + xi[:, None] ** 2) / (0.6 * pitch) ** 2)
    geometry = (
        ("influence_dx_m", inf_dx),
        ("influence_pitch_m", pitch),
        ("pitch_m", pitch),
        ("center_act", (3.5, 3.5)),
        ("tilt_deg", (9.65, 0.0, 0.0)),
        ("flip_lr", False),
    )
    steps = [
        ("multiply", "pupil"),
        ("normalize",),
        ("dm", "dm1", geometry),
        ("lens", 0.5),
        ("propagate", 0.5, "focus", True),
    ]
    plan = compile_train(steps, lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX)
    arrays = {**_arrays(), "dm1": jnp.zeros((8, 8)), "dm1_influence": influence}
    model = RomanFull(
        arrays=arrays,
        program=plan.program,
        n=N,
        lam_m=LAM,
        pupil_diam_pix=DPIX,
        final_dx_m=plan.final.dx,
    )

    def loss(h):
        m = eqx.tree_at(lambda mm: mm.arrays["dm1"], model, h)
        return jnp.sum(
            jnp.abs(m()["end"][N // 2 - 3 : N // 2 + 4, N // 2 + 2 : N // 2 + 9]) ** 2
        )

    h0 = jnp.asarray(np.random.default_rng(0).normal(0.0, 5e-9, (8, 8)))
    # A mirror that stands back by s delays the light by 2 s.
    only = compile_train(
        [("dm", "dm1", geometry)],
        lam_m=LAM,
        n=N,
        beam_diameter_m=D,
        pupil_diam_pix=DPIX,
    )
    behind = RomanFull(
        {"dm1": h0, "dm1_influence": influence}, only.program, N, LAM, DPIX, D / DPIX
    )()["end"]
    surface = dm_surface(
        h0, influence, grid_npix=N, grid_dx_m=D / DPIX, **dict(geometry)
    )
    np.testing.assert_allclose(behind, np.exp(4j * np.pi * surface / LAM), rtol=1e-13)
    v = jnp.zeros((8, 8)).at[3, 4].set(1.0)
    _, jvp = jax.jvp(loss, (h0,), (v,))
    eps = 1e-11
    fd = (loss(h0 + eps * v) - loss(h0 - eps * v)) / (2 * eps)
    assert float(jvp) == pytest.approx(float(fd), rel=1e-5)
    assert abs(float(jvp)) > 0.0


def _closed_form_terms(x, y):
    """The 22 Noll terms as explicit polynomials (an independent reference)."""
    r2 = x**2 + y**2
    r = np.sqrt(r2)
    r3, r4, r5, r6 = r**3, r**4, r**5, r**6
    t = np.arctan2(y, x)
    return [
        np.ones_like(r),
        2 * x,
        2 * y,
        np.sqrt(3) * (2 * r2 - 1),
        np.sqrt(6) * r2 * np.sin(2 * t),
        np.sqrt(6) * r2 * np.cos(2 * t),
        np.sqrt(8) * (3 * r3 - 2 * r) * np.sin(t),
        np.sqrt(8) * (3 * r3 - 2 * r) * np.cos(t),
        np.sqrt(8) * r3 * np.sin(3 * t),
        np.sqrt(8) * r3 * np.cos(3 * t),
        np.sqrt(5) * (6 * r4 - 6 * r2 + 1),
        np.sqrt(10) * (4 * r4 - 3 * r2) * np.cos(2 * t),
        np.sqrt(10) * (4 * r4 - 3 * r2) * np.sin(2 * t),
        np.sqrt(10) * r4 * np.cos(4 * t),
        np.sqrt(10) * r4 * np.sin(4 * t),
        np.sqrt(12) * (10 * r5 - 12 * r3 + 3 * r) * np.cos(t),
        np.sqrt(12) * (10 * r5 - 12 * r3 + 3 * r) * np.sin(t),
        np.sqrt(12) * (5 * r5 - 4 * r3) * np.cos(3 * t),
        np.sqrt(12) * (5 * r5 - 4 * r3) * np.sin(3 * t),
        np.sqrt(12) * r5 * np.cos(5 * t),
        np.sqrt(12) * r5 * np.sin(5 * t),
        np.sqrt(7) * (20 * r6 - 30 * r4 + 12 * r2 - 1),
    ]


# tol: algorithm, summation order and the owner's radial sums differ from the loop
# and explicit polynomials by a few ULP of the map scale (measured 7e-16; 4x margin
# rounded up)
POLARIZATION_RTOL = 3e-15


@pytest.mark.parametrize(
    ("nlam", "lam_m", "condition"),
    [(6, 575e-9, 1), (6, 950e-9, -2), (11, 460e-9, 2), (11, 925e-9, 10)],
)
def test_polarization_maps_match_explicit_noll_terms(nlam, lam_m, condition):
    """Maps equal a loop over explicit Noll polynomials, to 1.1 pupil diameters."""
    rng = np.random.default_rng(3)
    zamp = rng.normal(size=(2, 2, nlam, 22)) * 1e-2
    zpha = rng.normal(size=(2, 2, nlam, 22)) * 1e-9
    pupil_diam_pix = 64.0
    amp, pha = polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, condition)

    lams = (np.arange(nlam) * (500 // (nlam - 1)) + 450) * 1.0e-9
    n = (round(pupil_diam_pix * 1.1) // 2) * 2
    x = (np.arange(n) - n // 2) / (pupil_diam_pix / 2.0)
    basis = _closed_form_terms(x[None, :], x[:, None])
    conditions = (-1, 1, -2, 2) if condition == 10 else (condition,)
    amp_ref = np.zeros((n, n))
    pha_ref = np.zeros((n, n))
    for c in conditions:
        i, j = (0 if abs(c) == 1 else 1), (0 if c < 0 else 1)
        a = np.zeros((n, n)) + np.interp(lam_m, lams, zamp[i, j, :, 0])
        p = np.zeros((n, n))
        for k in range(1, 22):
            a += np.interp(lam_m, lams, zamp[i, j, :, k]) * basis[k]
            p += np.interp(lam_m, lams, zpha[i, j, :, k]) * basis[k]
        amp_ref += a / len(conditions)
        pha_ref += p / len(conditions)
    assert np.hypot(*np.meshgrid(x, x)).max() > 1.0
    np.testing.assert_allclose(
        amp, amp_ref, rtol=0, atol=POLARIZATION_RTOL * np.abs(amp_ref).max()
    )
    np.testing.assert_allclose(
        pha, pha_ref, rtol=0, atol=POLARIZATION_RTOL * np.abs(pha_ref).max()
    )


def _pair_fixture(strength):
    """Build four synthetic pair maps and the matching mean-aberration model."""
    _, model = _model()
    dtype = model.arrays["pupil"].dtype
    pupil = np.asarray(model.arrays["pupil"])
    x = (np.arange(N) - N // 2) / (DPIX / 2)
    xx, yy = np.meshgrid(x, x)
    r2 = xx**2 + yy**2
    modes = np.stack([xx, yy, 2.0 * r2 - 1.0]) * pupil

    rng = np.random.default_rng(0)
    amp_coeff = rng.normal(size=(4, 3))
    pha_coeff = rng.normal(size=(4, 3))
    # Keep the mean aberration nonzero but small compared with inter-pair spread
    # so cubic cross-terms stay small across the second-order scaling ladder.
    amp_coeff = amp_coeff - 0.85 * amp_coeff.mean(axis=0, keepdims=True)
    pha_coeff = pha_coeff - 0.85 * pha_coeff.mean(axis=0, keepdims=True)

    a_maps = np.einsum("cm,mij->cij", amp_coeff, modes)
    p_maps = np.einsum("cm,mij->cij", pha_coeff, modes)
    a_maps = a_maps / np.max(np.abs(a_maps), axis=(1, 2), keepdims=True)
    p_maps = p_maps / np.max(np.abs(p_maps), axis=(1, 2), keepdims=True)

    pupils = pupil[None, :, :] * (1.0 + strength * a_maps)
    opds = (strength * p_maps) * (LAM / (2.0 * np.pi))

    pair_arrays = {
        "pupil": jnp.asarray(pupils, dtype=dtype),
        "map": jnp.asarray(opds, dtype=dtype),
    }
    mean_model = eqx.tree_at(
        lambda m: (m.arrays["pupil"], m.arrays["map"]),
        model,
        (jnp.mean(pair_arrays["pupil"], axis=0), jnp.mean(pair_arrays["map"], axis=0)),
    )
    return model, pair_arrays, mean_model


def _pair_fields(model, pair_arrays):
    """Stack the four single-pair end fields from independent runs."""
    fields = []
    for idx in range(len(POLARIZATION_PAIRS)):
        pair_model = eqx.tree_at(
            lambda m: (m.arrays["pupil"], m.arrays["map"]),
            model,
            (pair_arrays["pupil"][idx], pair_arrays["map"][idx]),
        )
        fields.append(pair_model()["end"])
    return jnp.stack(fields)


def _identity_rhs(fields, e10):
    """Three-term decomposition of I_unpol - |E_10|^2 from pair and mean fields."""
    ebar = jnp.mean(fields, axis=0)
    e2 = ebar - e10
    return (
        jnp.mean(jnp.abs(fields - ebar[None, :, :]) ** 2, axis=0)
        + 2.0 * jnp.real(jnp.conj(e10) * e2)
        + jnp.abs(e2) ** 2
    )


@pytest.mark.parametrize(("nlam", "lam_m"), [(6, 575e-9), (11, 925e-9)])
def test_polarization_pair_maps_match_single_conditions(nlam, lam_m):
    """Stacked pair maps match polarization_maps for each POLARIZATION_PAIRS entry.

    Tolerance: 4 ULP at the returned dtype (floating-point rounding of cast).
    Fails if POLARIZATION_PAIRS order, map stacking, or public exports diverge
    from polarization_maps.
    """
    assert POLARIZATION_PAIRS == (-2, -1, 1, 2)
    for name in (
        "POLARIZATION_PAIRS",
        "polarization_pair_maps",
        "unpolarized_intensity",
    ):
        assert name in roman_full.__all__

    rng = np.random.default_rng(3)
    zamp = rng.normal(size=(2, 2, nlam, 22)) * 1e-2
    zpha = rng.normal(size=(2, 2, nlam, 22)) * 1e-9
    pupil_diam_pix = 64.0

    amps, phas = polarization_pair_maps(zamp, zpha, lam_m, pupil_diam_pix)
    n = (round(pupil_diam_pix * 1.1) // 2) * 2
    assert amps.shape == (4, n, n)
    assert phas.shape == (4, n, n)

    for idx, cond in enumerate(POLARIZATION_PAIRS):
        amp_c, pha_c = polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, cond)
        np.testing.assert_allclose(
            np.asarray(amps[idx]),
            np.asarray(amp_c),
            rtol=0,
            atol=4 * eps(amps.dtype) * float(np.max(np.abs(amp_c))),
        )
        np.testing.assert_allclose(
            np.asarray(phas[idx]),
            np.asarray(pha_c),
            rtol=0,
            atol=4 * eps(phas.dtype) * float(np.max(np.abs(pha_c))),
        )


def _fft_levels():
    """Butterfly levels one train run passes a field through.

    A ``ptp`` operation is a forward and an inverse 2-D FFT, ``stw`` and ``wts``
    one each; a 2-D FFT of an ``N x N`` field has ``2 log2(N)`` butterfly levels.
    """
    plan, _ = _model()
    kinds = [op.kind for ins in plan.program if ins[0] == "ops" for op in ins[1]]
    n_fft = 2 * kinds.count("ptp") + kinds.count("stw") + kinds.count("wts")
    return n_fft * 2 * (N.bit_length() - 1)


def test_unpolarized_intensity_equal_maps_matches_single_run():
    """Four identical pair maps match a single run's intensity within a derived bound.

    Tolerance (floating-point): the batched ``lax.map`` run and the single run are
    the same arithmetic compiled in two fusion orders, so they differ only by
    rounding. Each butterfly level rounds an element by at most one unit
    roundoff, ``eps / 2``, relative to the peak. Counting the levels from the
    compiled plan gives ``L = n_fft * 2 log2(N)``: four propagations of two 2-D
    FFTs, one ``stw``, one ``wts``, so ``10 * 12 = 120``. Two runs, each within
    ``L eps / 2`` of the exact result, differ by at most ``L eps``. Summing the
    four weighted copies adds at most ``3`` more roundings of ``eps / 2``, taken
    here as ``3 eps``. The bound is ``(L + 3) eps`` of the single-run peak. The
    runner showed 11 eps against it, the random walk ``sqrt(L) eps`` of the same
    levels.
    Fails if the default total weight differs from one (an O(1) peak error, about
    ten orders above the bound).
    """
    model, pair_arrays, _ = _pair_fixture(0.05)
    pupil_single = pair_arrays["pupil"][0]
    map_single = pair_arrays["map"][0]
    equal_pairs = {
        "pupil": jnp.stack([pupil_single] * 4),
        "map": jnp.stack([map_single] * 4),
    }

    got = unpolarized_intensity(model, equal_pairs)
    single_model = eqx.tree_at(
        lambda m: (m.arrays["pupil"], m.arrays["map"]),
        model,
        (pupil_single, map_single),
    )
    expected = jnp.abs(single_model()["end"]) ** 2

    assert got.dtype == expected.dtype
    peak = float(jnp.max(expected))
    n_adds = len(POLARIZATION_PAIRS) - 1
    np.testing.assert_allclose(
        np.asarray(got),
        np.asarray(expected),
        rtol=0,
        atol=(_fft_levels() + n_adds) * eps(expected.dtype) * peak,
    )


def test_unpolarized_intensity_satisfies_mean_aberration_identity():
    """I_unpol - |E_10|^2 matches its three-term field decomposition.

    Tolerance (exact-algebra, rounding-limited): the left side is a difference of
    two intensities and the right side is built from separately run fields, so
    each side carries the rounding of independent runs. One run is within
    ``L eps / 2`` of exact in field, so ``L eps`` in intensity, with ``L`` the
    butterfly levels counted from the plan (``_fft_levels``). The left side
    errs by at most ``L eps (||I_unpol|| + ||I_10||)`` in L2, and the right side
    by the same order (its cross term carries ``|E_10|`` times a field error), so
    the residual is at most ``2 L eps (||I_unpol|| + ||I_10||)``. The relative
    residual divides by ``||rhs||``, which is much smaller than the intensities
    because the identity subtracts nearly equal ones: the bound is
    ``2 L eps (||I_unpol|| + ||I_10||) / ||rhs||``, with the amplification
    ratio computed here.
    Fails if unpolarized_intensity forms a coherent mean of fields, returns the
    mean-aberration intensity, or uses a wrong normalization; each leaves an
    O(1e-2 to 1) relative residual, far above the bound.
    """
    model, pair_arrays, mean_model = _pair_fixture(0.05)
    i_unpol = unpolarized_intensity(model, pair_arrays)
    fields = _pair_fields(model, pair_arrays)
    e10 = mean_model()["end"]
    i10 = jnp.abs(e10) ** 2

    lhs = i_unpol - i10
    rhs = _identity_rhs(fields, e10)
    rhs_norm = float(jnp.linalg.norm(rhs))
    assert rhs_norm > 0.0
    amplification = (
        float(jnp.linalg.norm(i_unpol)) + float(jnp.linalg.norm(i10))
    ) / rhs_norm
    rel_residual = float(jnp.linalg.norm(lhs - rhs)) / rhs_norm
    assert rel_residual <= 2 * _fft_levels() * eps(i_unpol.dtype) * amplification


def test_unpolarized_minus_mean_aberration_scales_as_second_order():
    """Image-summed |I_unpol - |E_10|^2| falls at order 2 as perturbation shrinks.

    Tolerance: observed order in [1.9, 2.1] on the last two halvings (asymptotic
    order 2). Fails if a first-order bias is introduced or if the unpolarized
    intensity does not reduce to the mean-aberration run as strength vanishes.
    """
    strengths = (0.2, 0.1, 0.05, 0.025)
    diffs = []
    for strength in strengths:
        model, pair_arrays, mean_model = _pair_fixture(strength)
        i_unpol = unpolarized_intensity(model, pair_arrays)
        i_mean = jnp.abs(mean_model()["end"]) ** 2
        diffs.append(float(jnp.sum(jnp.abs(i_unpol - i_mean))))

    assert diffs[-1] > 0.0
    orders = [
        np.log(diffs[i] / diffs[i + 1]) / np.log(2.0) for i in range(len(diffs) - 1)
    ]
    for order in orders[-2:]:
        assert 1.9 <= order <= 2.1


def test_unpolarized_intensity_identity_rejects_coherent_and_mean_mutants():
    """Coherent-mean and mean-aberration mutants differ by >1e-6 and fail identity.

    Tolerance: >1e-6 relative difference from unpolarized_intensity and >1e-12
    relative residual on the exact identity (mutation). Fails if the fixture is
    too weak for the identity test to tell these two wrong models apart.
    """
    model, pair_arrays, mean_model = _pair_fixture(0.05)
    i_unpol = unpolarized_intensity(model, pair_arrays)
    fields = _pair_fields(model, pair_arrays)
    e10 = mean_model()["end"]
    i10 = jnp.abs(e10) ** 2
    rhs = _identity_rhs(fields, e10)

    coherent_mean = jnp.abs(jnp.mean(fields, axis=0)) ** 2
    mean_aberration = i10

    unpol_norm = float(jnp.linalg.norm(i_unpol))
    rhs_norm = float(jnp.linalg.norm(rhs))
    for mutant in (coherent_mean, mean_aberration):
        rel_diff = float(jnp.linalg.norm(mutant - i_unpol)) / unpol_norm
        assert rel_diff > 1e-6
        identity_residual = float(jnp.linalg.norm((mutant - i10) - rhs)) / rhs_norm
        assert identity_residual > 1e-12


def test_unpolarized_intensity_weights_and_image_callable():
    """Explicit, asymmetric, channel weights and image callables match direct sums.

    Tolerance: 8 ULP of peak (floating-point).
    Fails if weights are ignored or misordered (including reversed pair order),
    if default total weight or equal weighting diverges from (0.25,)*4, or if an
    image callable (scaling or phase-sensitive) is not applied before squaring.
    """
    model, pair_arrays, _ = _pair_fixture(0.05)
    default = unpolarized_intensity(model, pair_arrays)
    explicit = unpolarized_intensity(model, pair_arrays, weights=(0.25,) * 4)
    np.testing.assert_allclose(
        np.asarray(default),
        np.asarray(explicit),
        rtol=0,
        atol=8 * eps(default.dtype) * float(jnp.max(default)),
    )

    fields = _pair_fields(model, pair_arrays)
    channel = unpolarized_intensity(model, pair_arrays, weights=(0, 0.5, 0.5, 0))
    expected_channel = 0.5 * jnp.abs(fields[1]) ** 2 + 0.5 * jnp.abs(fields[2]) ** 2
    np.testing.assert_allclose(
        np.asarray(channel),
        np.asarray(expected_channel),
        rtol=0,
        atol=8 * eps(expected_channel.dtype) * float(jnp.max(expected_channel)),
    )

    asymmetric_weights = (0.1, 0.2, 0.3, 0.4)
    asymmetric = unpolarized_intensity(model, pair_arrays, weights=asymmetric_weights)
    expected_asymmetric = sum(
        w * jnp.abs(fields[idx]) ** 2 for idx, w in enumerate(asymmetric_weights)
    )
    np.testing.assert_allclose(
        np.asarray(asymmetric),
        np.asarray(expected_asymmetric),
        rtol=0,
        atol=8 * eps(expected_asymmetric.dtype) * float(jnp.max(expected_asymmetric)),
    )

    scaled = unpolarized_intensity(model, pair_arrays, image=lambda f: 2 * f)
    expected_scaled = 4 * default
    np.testing.assert_allclose(
        np.asarray(scaled),
        np.asarray(expected_scaled),
        rtol=0,
        atol=8 * eps(expected_scaled.dtype) * float(jnp.max(expected_scaled)),
    )

    def interfere(field):
        return field + jnp.roll(field, 1, axis=-1)

    interfered = unpolarized_intensity(model, pair_arrays, image=interfere)
    expected_interfered = 0.25 * sum(
        jnp.abs(interfere(fields[idx])) ** 2 for idx in range(len(POLARIZATION_PAIRS))
    )
    np.testing.assert_allclose(
        np.asarray(interfered),
        np.asarray(expected_interfered),
        rtol=0,
        atol=8 * eps(expected_interfered.dtype) * float(jnp.max(expected_interfered)),
    )


def test_unpolarized_intensity_keeps_model_dtype_when_image_widens():
    """A widening image callback still returns the model's float32 precision.

    Tolerance: 8 ULP of peak (floating-point).
    Fails if unpolarized_intensity lets the image callback widen the output
    dtype above the model's precision.
    """
    model, pair_arrays, _ = _pair_fixture(0.05)
    model32 = canonical(model, precision="float32")
    pair_arrays32 = canonical(pair_arrays, precision="float32")
    ref = unpolarized_intensity(model32, pair_arrays32)
    widened = unpolarized_intensity(
        model32, pair_arrays32, image=lambda f: f.astype(jnp.complex128)
    )
    assert widened.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(widened),
        np.asarray(ref),
        rtol=0,
        atol=8 * eps(ref.dtype) * float(jnp.max(ref)),
    )


def test_unpolarized_intensity_casts_integer_image_callback_before_squaring():
    """An integer-valued image callback casts to model precision before squaring.

    Tolerance: 8 ULP of 2.5e9 (floating-point).
    Fails if an int32 callback result is squared before casting to the model's
    floating dtype and overflows int32.
    """
    model, pair_arrays, _ = _pair_fixture(0.05)
    got = unpolarized_intensity(
        model,
        pair_arrays,
        image=lambda f: jnp.full(f.shape, 50000, dtype=jnp.int32),
    )
    expected = 2.5e9
    assert got.dtype == model.arrays["pupil"].dtype
    np.testing.assert_allclose(
        np.asarray(got),
        expected,
        rtol=0,
        atol=8 * eps(got.dtype) * expected,
    )


def test_unpolarized_intensity_rejects_invalid_weights_and_pair_arrays():
    """Invalid weights, unknown keys, and bad stack shapes raise ValueError.

    Fails if host-side validation misses negative weights, wrong weight count,
    weights outside the 1e-12 sum-to-one tolerance, unknown array keys, or
    mismatched stack shapes, or rejects weights within the 1e-12 tolerance.
    """
    model, pair_arrays, _ = _pair_fixture(0.05)
    dtype = model.arrays["pupil"].dtype

    accepted = unpolarized_intensity(
        model, pair_arrays, weights=(0.25, 0.25, 0.25, 0.25 + 5e-13)
    )
    assert accepted.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(accepted)))

    for bad_weights in (
        (-0.25, 0.5, 0.5, 0.25),
        (0.5, 0.5),
        (0.2, 0.2, 0.2, 0.2, 0.2),
        (0.25, 0.25, 0.25, 0.5),
        (0.25, 0.25, 0.25, 0.15),
        (0.25, 0.25, 0.25, 0.25 + 1e-6),
        (0.25, 0.25, 0.25, 0.25 + 2e-12),
    ):
        with pytest.raises(ValueError):
            unpolarized_intensity(model, pair_arrays, weights=bad_weights)

    with pytest.raises(ValueError, match="missing_key"):
        unpolarized_intensity(model, {"missing_key": pair_arrays["pupil"]})

    with pytest.raises(ValueError, match="pupil"):
        unpolarized_intensity(model, {"pupil": pair_arrays["pupil"][:3]})

    with pytest.raises(ValueError, match="map"):
        unpolarized_intensity(
            model, {"map": jnp.zeros((4, N // 2, N // 2), dtype=dtype)}
        )


def test_unpolarized_intensity_check_grads_through_non_pair_leaf():
    """First and second reverse-mode derivatives match finite differences under jit.

    Tolerance: check_grads atol=1e-4, rtol=1e-4 at eps=1e-4 (finite-difference
    verification in float64). Fails if unpolarized_intensity breaks autodiff or
    jit compatibility for non-pair leaves of the model.
    """
    _, pair_arrays, _ = _pair_fixture(0.05)
    steps = [*_steps()[:5], ("multiply", "extra"), *_steps()[5:]]
    plan = compile_train(steps, lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX)
    x = (np.arange(N) - N // 2) / (DPIX / 2)
    xx, yy = np.meshgrid(x, x)
    extra0 = jnp.asarray(1.0 + 0.1 * np.cos(xx) * np.sin(yy))
    arrays = {**_arrays(), "extra": extra0}
    model = RomanFull(
        arrays=arrays,
        program=plan.program,
        n=N,
        lam_m=LAM,
        pupil_diam_pix=DPIX,
        final_dx_m=plan.final.dx,
    )

    def crop(field):
        return field[N // 2 - 8 : N // 2 + 8, N // 2 - 8 : N // 2 + 8]

    @jax.jit
    def loss(extra):
        m = eqx.tree_at(lambda mm: mm.arrays["extra"], model, extra)
        return jnp.sum(unpolarized_intensity(m, pair_arrays, image=crop))

    assert float(jnp.linalg.norm(jax.grad(loss)(extra0))) > 0.0
    check_grads(
        loss, (extra0,), order=2, modes=("rev",), eps=1e-4, atol=1e-4, rtol=1e-4
    )
